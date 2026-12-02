// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Context assembly and incremental tokenization.
//!
//! Routing on cache locality means knowing the exact block hashes of the prompt
//! before dispatching it. Recomputing those from scratch every turn would cost
//! O(context) per turn and O(context * turns) over a session — which for a long
//! agentic run is more work than the routing decision can possibly save.
//!
//! Because the conversation is append-only and Dynamo's block hashes are
//! computed per fixed-size block from tokens alone, only the newly completed
//! blocks need hashing on each turn. [`TokenBuffer`] keeps the running token
//! sequence, the block hashes, and the rolling sequence-hash chain, and extends
//! all three in place.
//!
//! A buffer is valid for exactly one tokenizer: block hashes are over token
//! ids, so a session that can be served by two different tokenizer families
//! needs one buffer per family. Frontier providers expose no hashes at all, and
//! are costed from the routing ledger instead.
//!
//! The buffer, not any rendered string, is the canonical prompt. Items are
//! encoded one at a time as they are pushed, so under a real BPE the buffer can
//! differ from an encoding of the concatenated text — a merge never crosses an
//! item boundary here. Local dispatch therefore ships these exact token ids,
//! which is what makes "the hashes describe the payload that was dispatched"
//! true by construction rather than by convention.
//! [`ContextAssembler::rendered`] exists for frontier providers, which accept
//! only text and tokenize it on their side.

use dynamo_kv_router::protocols::{
    BlockHashOptions, LocalBlockHash, compute_block_hash_for_seq, compute_next_seq_hash,
};
use dynamo_tokens::SequenceHash;

use crate::item::{Item, Role};

/// Minimal tokenizer seam.
///
/// Kept as a trait so the core stays free of model assets and tests stay
/// deterministic. A real deployment supplies an implementation backed by the
/// model's own tokenizer — the block hashes are only meaningful to a worker if
/// the token ids match what that worker would produce.
pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
}

/// Byte-level tokenizer used in tests.
///
/// Not a real BPE: it exists so the buffer's incremental behavior can be tested
/// without shipping a vocabulary.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteTokenizer;

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        text.as_bytes().iter().map(|b| *b as u32).collect()
    }
}

/// Append-only token sequence with incrementally maintained hashes.
pub struct TokenBuffer {
    tokens: Vec<u32>,
    block_size: u32,
    block_hashes: Vec<LocalBlockHash>,
    sequence_hashes: Vec<SequenceHash>,
}

impl TokenBuffer {
    pub fn new(block_size: u32) -> Self {
        assert!(block_size > 0, "block size must be non-zero");
        Self {
            tokens: Vec::new(),
            block_size,
            block_hashes: Vec::new(),
            sequence_hashes: Vec::new(),
        }
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Total tokens, i.e. the input sequence length of the next request.
    pub fn isl_tokens(&self) -> usize {
        self.tokens.len()
    }

    pub fn block_hashes(&self) -> &[LocalBlockHash] {
        &self.block_hashes
    }

    /// Rolling sequence hashes, the form the router matches prefixes on.
    pub fn sequence_hashes(&self) -> &[SequenceHash] {
        &self.sequence_hashes
    }

    /// Number of complete blocks for a given token count.
    ///
    /// Eagle speculative decoding shifts block boundaries by one token; the
    /// skeleton supports only the standard layout, and a session configured for
    /// Eagle would need this and [`BlockHashOptions::is_eagle`] threaded
    /// through together.
    fn complete_blocks(&self, token_count: usize) -> usize {
        token_count / self.block_size as usize
    }

    /// Append tokens, hashing only the blocks this append completes.
    ///
    /// Returns the number of newly completed blocks. The already-hashed prefix
    /// is never revisited, which is what keeps per-turn cost proportional to
    /// the delta rather than the conversation.
    pub fn append(&mut self, new_tokens: &[u32]) -> usize {
        if new_tokens.is_empty() {
            return 0;
        }

        let blocks_before = self.block_hashes.len();
        debug_assert_eq!(
            blocks_before,
            self.complete_blocks(self.tokens.len()),
            "block hashes must stay in step with the token buffer"
        );

        self.tokens.extend_from_slice(new_tokens);
        let blocks_after = self.complete_blocks(self.tokens.len());
        if blocks_after == blocks_before {
            return 0;
        }

        // Hash only the newly completed, block-aligned region. Block hashes
        // depend on the block's tokens and the salt seed alone -- not on
        // position -- so hashing this window matches hashing the whole
        // sequence and discarding the prefix. `sequence_hashes` is what carries
        // position, via the chain below.
        let stride = self.block_size as usize;
        let start = blocks_before * stride;
        let end = blocks_after * stride;
        let fresh = compute_block_hash_for_seq(
            &self.tokens[start..end],
            self.block_size,
            BlockHashOptions::default(),
        );
        debug_assert_eq!(fresh.len(), blocks_after - blocks_before);

        // Extend the rolling chain: the first block's sequence hash is its
        // block hash, and every later one folds in its parent.
        for block_hash in &fresh {
            let next = match self.sequence_hashes.last() {
                Some(parent) => compute_next_seq_hash(*parent, *block_hash),
                None => block_hash.0,
            };
            self.sequence_hashes.push(next);
        }
        self.block_hashes.extend(fresh);

        blocks_after - blocks_before
    }

    /// Recompute every hash from scratch. Reference implementation for tests.
    #[cfg(test)]
    fn recomputed_from_scratch(&self) -> (Vec<LocalBlockHash>, Vec<SequenceHash>) {
        let blocks =
            compute_block_hash_for_seq(&self.tokens, self.block_size, BlockHashOptions::default());
        let mut chain: Vec<SequenceHash> = Vec::with_capacity(blocks.len());
        for block_hash in &blocks {
            let next = match chain.last() {
                Some(parent) => compute_next_seq_hash(*parent, *block_hash),
                None => block_hash.0,
            };
            chain.push(next);
        }
        (blocks, chain)
    }
}

/// Owns the canonical item list and its derived token buffer.
pub struct ContextAssembler<T: Tokenizer> {
    tokenizer: T,
    items: Vec<Item>,
    buffer: TokenBuffer,
    /// The buffer's length after each item was pushed, so `item_token_ends[k]`
    /// is the token count of items `0..=k`. Kept as items arrive rather than
    /// re-encoded on demand: a caller asking how long a cached prefix was
    /// would otherwise tokenize the conversation a second time per turn.
    item_token_ends: Vec<usize>,
}

impl<T: Tokenizer> ContextAssembler<T> {
    pub fn new(tokenizer: T, block_size: u32) -> Self {
        Self {
            tokenizer,
            items: Vec::new(),
            buffer: TokenBuffer::new(block_size),
            item_token_ends: Vec::new(),
        }
    }

    /// Rebuild from a replayed item list, e.g. after a failover.
    pub fn rehydrate(tokenizer: T, block_size: u32, items: Vec<Item>) -> Self {
        let mut assembler = Self::new(tokenizer, block_size);
        for item in items {
            assembler.push(item);
        }
        assembler
    }

    /// Commit an item and extend the token buffer.
    ///
    /// Returns how many new blocks this completed — the quantity that bounds
    /// the routing work this turn will need.
    pub fn push(&mut self, item: Item) -> usize {
        let tokens = self.tokenizer.encode(&item.render());
        self.items.push(item);
        let completed = self.buffer.append(&tokens);
        self.item_token_ends.push(self.buffer.isl_tokens());
        completed
    }

    /// How many tokens items `0..=index` occupy in [`Self::buffer`], or `None`
    /// past the last item.
    ///
    /// The length of the prefix a cache marker on block `index` caches, in the
    /// units the ledger and every quote count in — the local tokenizer's, not
    /// the provider's, which is the same approximation `isl_tokens` already
    /// makes for a frontier prompt.
    pub fn tokens_through(&self, index: usize) -> Option<usize> {
        self.item_token_ends.get(index).copied()
    }

    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// The textual counterpart of the token buffer.
    ///
    /// Renders are concatenated with no separator: [`Item::render`] already
    /// prefixes `<|role|>`, so every item is self-delimiting and there is
    /// exactly one canonical rendering for a caller to produce. For a
    /// concatenation-preserving tokenizer such as [`ByteTokenizer`],
    /// `encode(rendered())` equals [`Self::buffer`]'s tokens exactly. A real
    /// BPE may merge across an item boundary, which is why the per-item buffer
    /// stays canonical and this text is only ever handed to frontier providers.
    pub fn rendered(&self) -> String {
        self.items.iter().map(Item::render).collect()
    }

    /// [`Self::rendered`], and the byte offsets its item boundaries fall on.
    ///
    /// **The same string, plus the structure that was already implicit in it.**
    /// A provider whose prompt cache only works with explicit breakpoints —
    /// Anthropic is the one roundhouse speaks — has to be told where a stable
    /// prefix ends, and the only honest answer is the place one item's render
    /// stops and the next begins. Deriving that here rather than in a client is
    /// what keeps it a *slicing* of the canonical render instead of a second
    /// projection of the item list: re-rendering items anywhere else would give
    /// something able to disagree with `rendered()`, and therefore with
    /// `turn_id_for` and every block hash.
    ///
    /// The offsets are interior: `n` items give `n - 1` boundaries, never `0`
    /// and never `len()`, because a boundary at either edge would name an empty
    /// segment — and an empty content block is a request the Messages schema
    /// rejects outright. An empty assembler and a one-item one both give none,
    /// which reads downstream as "no structure known" and costs nothing: with a
    /// single item there is no stable prefix to mark yet anyway.
    pub fn rendered_with_boundaries(&self) -> (String, Vec<usize>) {
        let mut rendered = String::new();
        let mut boundaries = Vec::with_capacity(self.items.len().saturating_sub(1));
        for (index, item) in self.items.iter().enumerate() {
            if index > 0 {
                boundaries.push(rendered.len());
            }
            rendered.push_str(&item.render());
        }
        (rendered, boundaries)
    }

    /// Each item's role, one per segment [`Self::rendered_with_boundaries`]
    /// describes and in the same order.
    ///
    /// Read off the items rather than parsed back out of the render, so a
    /// client grouping segments by role does not re-derive anything from the
    /// text it is slicing.
    pub fn item_roles(&self) -> Vec<Role> {
        self.items.iter().map(|item| item.role).collect()
    }

    pub fn buffer(&self) -> &TokenBuffer {
        &self.buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::ResponseId;
    use crate::item::{ItemContent, Role};

    const BLOCK: u32 = 16;

    fn tokens(n: usize, seed: u32) -> Vec<u32> {
        (0..n).map(|i| seed.wrapping_add(i as u32) % 1000).collect()
    }

    #[test]
    fn incremental_hashing_matches_a_full_recompute() {
        let mut buffer = TokenBuffer::new(BLOCK);
        // Appends deliberately unaligned to the block size, so most of them
        // leave a partial block that the next append must complete.
        for (step, size) in [7usize, 13, 5, 40, 1, 22, 9].iter().enumerate() {
            buffer.append(&tokens(*size, step as u32 * 31));
        }

        let (expected_blocks, expected_chain) = buffer.recomputed_from_scratch();
        assert_eq!(buffer.block_hashes(), expected_blocks.as_slice());
        assert_eq!(buffer.sequence_hashes(), expected_chain.as_slice());
        assert_eq!(
            buffer.block_hashes().len(),
            buffer.isl_tokens() / BLOCK as usize
        );
    }

    #[test]
    fn appending_in_one_shot_equals_appending_piecewise() {
        let whole = tokens(200, 5);

        let mut one_shot = TokenBuffer::new(BLOCK);
        one_shot.append(&whole);

        let mut piecewise = TokenBuffer::new(BLOCK);
        for chunk in whole.chunks(7) {
            piecewise.append(chunk);
        }

        assert_eq!(one_shot.block_hashes(), piecewise.block_hashes());
        assert_eq!(one_shot.sequence_hashes(), piecewise.sequence_hashes());
    }

    #[test]
    fn a_partial_block_produces_no_hashes_until_it_completes() {
        let mut buffer = TokenBuffer::new(BLOCK);
        assert_eq!(buffer.append(&tokens(15, 0)), 0);
        assert!(buffer.block_hashes().is_empty());

        // One more token closes the first block.
        assert_eq!(buffer.append(&tokens(1, 99)), 1);
        assert_eq!(buffer.block_hashes().len(), 1);
    }

    #[test]
    fn a_shared_prefix_yields_a_shared_sequence_hash_chain() {
        let prefix = tokens(64, 1);

        let mut a = TokenBuffer::new(BLOCK);
        a.append(&prefix);
        a.append(&tokens(32, 700));

        let mut b = TokenBuffer::new(BLOCK);
        b.append(&prefix);
        b.append(&tokens(32, 900));

        // The shared prefix must hash identically -- this is exactly what the
        // router matches on -- while the divergent tails must not.
        let shared = prefix.len() / BLOCK as usize;
        assert_eq!(a.sequence_hashes()[..shared], b.sequence_hashes()[..shared]);
        assert_ne!(a.sequence_hashes()[shared], b.sequence_hashes()[shared]);
    }

    #[test]
    fn assembler_grows_the_buffer_monotonically_across_turns() {
        let mut assembler = ContextAssembler::new(ByteTokenizer, BLOCK);
        assembler.push(Item::system_text("you are a careful assistant"));

        let mut previous = assembler.buffer().isl_tokens();
        for turn in 0..10 {
            assembler.push(Item::user_text(format!("question number {turn}")));
            let current = assembler.buffer().isl_tokens();
            assert!(current > previous, "context must grow every turn");
            previous = current;
        }
        assert_eq!(assembler.items().len(), 11);
    }

    #[test]
    fn the_rendered_prompt_tokenizes_to_exactly_the_buffer() {
        let mut assembler = ContextAssembler::new(ByteTokenizer, BLOCK);
        assembler.push(Item::system_text("you are a careful assistant"));
        assembler.push(Item::user_text("first question"));
        assembler.push(Item::assistant_text("first answer", ResponseId::new("r1")));
        assembler.push(Item::user_text("second question"));

        // The hashes we route on are computed over the buffer, so any text form
        // of the same context must tokenize back to it. A separator between
        // items -- or any other second rendering -- would put the router on a
        // prefix nobody ever sends.
        assert_eq!(
            ByteTokenizer.encode(&assembler.rendered()),
            assembler.buffer().tokens()
        );
    }

    /// **The boundaries are a slicing of the render, not a second rendering.**
    ///
    /// Everything a cache breakpoint buys depends on this: a client cuts the
    /// prompt at these offsets and sends the pieces, so if the pieces did not
    /// rejoin to the exact string `turn_id_for` hashed, the provider would be
    /// prefilling a prompt the router priced something else for — silently, and
    /// on every turn.
    #[test]
    fn item_boundaries_slice_the_rendered_prompt_and_change_nothing_about_it() {
        let mut assembler = ContextAssembler::new(ByteTokenizer, BLOCK);
        let items = [
            Item::system_text("you are a careful assistant"),
            Item::user_text("first question"),
            Item::assistant_text("first answer", ResponseId::new("r1")),
            // A multi-byte item, because a boundary that landed inside a
            // codepoint would panic the client that sliced on it.
            Item::user_text("¿segunda pregunta?"),
        ];
        for item in items.clone() {
            assembler.push(item);
        }

        let (rendered, boundaries) = assembler.rendered_with_boundaries();
        assert_eq!(
            rendered,
            assembler.rendered(),
            "the accessor must not change the canonical render"
        );
        assert_eq!(boundaries.len(), items.len() - 1, "interior offsets only");

        let mut cut = Vec::new();
        let mut start = 0;
        for &boundary in &boundaries {
            assert!(rendered.is_char_boundary(boundary));
            assert!(boundary > 0 && boundary < rendered.len());
            cut.push(&rendered[start..boundary]);
            start = boundary;
        }
        cut.push(&rendered[start..]);

        assert_eq!(cut.concat(), rendered, "the segments rejoin byte-exactly");
        assert_eq!(
            cut,
            items.iter().map(Item::render).collect::<Vec<_>>(),
            "and each segment is exactly one item's render"
        );
        assert!(boundaries.windows(2).all(|pair| pair[0] < pair[1]));
    }

    /// **One role per segment, in segment order.** A client that groups the
    /// segments into messages by role reads these two accessors side by side,
    /// so a role list one short, or shifted by one, would put an item's text
    /// under its neighbour's role and still rejoin byte-exactly.
    #[test]
    fn item_roles_line_up_with_the_segments_the_boundaries_cut() {
        let mut assembler = ContextAssembler::new(ByteTokenizer, BLOCK);
        let items = [
            Item::system_text("you are a careful assistant"),
            Item {
                role: Role::Developer,
                content: ItemContent::Text {
                    text: "prefer small diffs".into(),
                },
                response_id: None,
            },
            Item::user_text("first question"),
            Item {
                role: Role::Assistant,
                content: ItemContent::ToolCall {
                    call_id: "call_1".into(),
                    name: "grep".into(),
                    arguments: "{}".into(),
                    namespace: None,
                },
                response_id: None,
            },
            Item {
                role: Role::Tool,
                content: ItemContent::ToolResult {
                    call_id: "call_1".into(),
                    output: "3 hits".into(),
                },
                response_id: None,
            },
            Item::assistant_text("first answer", ResponseId::new("r1")),
            Item::user_text("¿segunda pregunta?"),
        ];
        for item in items.clone() {
            assembler.push(item);
        }

        let (rendered, boundaries) = assembler.rendered_with_boundaries();
        let roles = assembler.item_roles();
        assert_eq!(roles.len(), boundaries.len() + 1);
        assert_eq!(
            roles,
            items.iter().map(|item| item.role).collect::<Vec<_>>()
        );

        let mut start = 0;
        for (index, role) in roles.iter().enumerate() {
            let end = boundaries.get(index).copied().unwrap_or(rendered.len());
            let segment = &rendered[start..end];
            assert!(
                segment.starts_with(&format!("<|{}|>", role.as_str())),
                "segment {index} is {segment:?} but its role is {role:?}"
            );
            start = end;
        }
    }

    #[test]
    fn a_context_with_fewer_than_two_items_names_no_boundary() {
        // Not an edge case to tolerate but the honest answer: with one item
        // there is no *stable prefix* distinct from this turn's input, so there
        // is nothing a breakpoint could usefully mark.
        let mut assembler = ContextAssembler::new(ByteTokenizer, BLOCK);
        assert_eq!(
            assembler.rendered_with_boundaries(),
            (String::new(), Vec::new())
        );

        assembler.push(Item::user_text("hello"));
        let (rendered, boundaries) = assembler.rendered_with_boundaries();
        assert_eq!(rendered, "<|user|>hello");
        assert!(boundaries.is_empty());

        // The second item is the first boundary, and it is the length of the
        // first render rather than a count of anything.
        assembler.push(Item::user_text("again"));
        let (_, boundaries) = assembler.rendered_with_boundaries();
        assert_eq!(boundaries, vec!["<|user|>hello".len()]);
    }

    /// The prefix through an item is the buffer's length when that item was
    /// pushed — a running sum of per-item encodings, never a re-encoding of
    /// the joined render, which a BPE could merge differently.
    #[test]
    fn tokens_through_an_item_is_the_buffer_length_when_it_was_pushed() {
        let mut assembler = ContextAssembler::new(ByteTokenizer, BLOCK);
        assert_eq!(assembler.tokens_through(0), None);

        assembler.push(Item::user_text("hello"));
        assembler.push(Item::user_text("again, longer"));
        assert_eq!(assembler.tokens_through(0), Some("<|user|>hello".len()));
        assert_eq!(
            assembler.tokens_through(1),
            Some(assembler.buffer().isl_tokens()),
            "the last item's end is the whole buffer"
        );
        assert_eq!(assembler.tokens_through(2), None, "past the last item");
    }

    #[test]
    fn a_rehydrated_log_containing_a_tool_call_needs_no_new_branch() {
        // The other half of "reusing `ItemAppended` costs zero changes here",
        // checked rather than asserted. A tool call is an ordinary `Item` whose
        // content already has a rendering, so the assembler sees nothing new;
        // had it needed a branch, such a session's successor would rehydrate a
        // different prompt than the node it replaced and every block hash after
        // the call would move.
        //
        // **The call is the agent's own now (M10.0).** It used to be a synthetic
        // `fetch_steer` this deployment emitted, stamped with its response id;
        // no verdict maps to a tool call any more, so the only tool calls in a
        // log are the ones a client ran of its own accord — and the stamped
        // assistant *text* below is what a steer looks like instead. Both are in
        // the fixture, because the claim is about every content shape passing
        // through the assembler unbranched.
        let items = vec![
            Item::system_text("you are a careful assistant"),
            Item::user_text("first question"),
            Item {
                role: Role::Assistant,
                content: ItemContent::ToolCall {
                    call_id: "call_theirs".into(),
                    name: "grep".into(),
                    arguments: r#"{"q":"parser"}"#.into(),
                    namespace: None,
                },
                response_id: None,
            },
            Item {
                role: Role::Tool,
                content: ItemContent::ToolResult {
                    call_id: "call_theirs".into(),
                    output: "3 hits".into(),
                },
                response_id: None,
            },
            Item {
                role: Role::Assistant,
                content: ItemContent::Text {
                    text: "narrow the search\n\n> first question".into(),
                },
                response_id: Some(ResponseId::new("resp_1")),
            },
            Item::user_text("second question"),
        ];

        let mut original = ContextAssembler::new(ByteTokenizer, BLOCK);
        for item in items.clone() {
            original.push(item);
        }
        let restored = ContextAssembler::rehydrate(ByteTokenizer, BLOCK, items);

        assert_eq!(restored.buffer().tokens(), original.buffer().tokens());
        assert_eq!(
            restored.buffer().sequence_hashes(),
            original.buffer().sequence_hashes()
        );
        assert_eq!(
            ByteTokenizer.encode(&restored.rendered()),
            restored.buffer().tokens(),
            "and the text form a frontier provider is handed still tokenizes \
             back to the buffer the router priced"
        );
    }

    #[test]
    fn rehydrating_from_items_reproduces_the_buffer_exactly() {
        let mut original = ContextAssembler::new(ByteTokenizer, BLOCK);
        for turn in 0..6 {
            original.push(Item::user_text(format!(
                "turn {turn} with some padding text"
            )));
        }

        let restored = ContextAssembler::rehydrate(ByteTokenizer, BLOCK, original.items().to_vec());

        // This is the failover path: a successor node replays the item log and
        // must arrive at byte-identical routing inputs.
        assert_eq!(restored.buffer().tokens(), original.buffer().tokens());
        assert_eq!(
            restored.buffer().sequence_hashes(),
            original.buffer().sequence_hashes()
        );
    }
}
