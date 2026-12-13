//! The `strata_poly` adapter's API-side wiring: the prompt codec over the
//! pack's verified BPE. The adapter never encodes with anything unverified,
//! so the codec is built only from a tokenizer the pack identity check
//! already accepted (`verify_pack_tokenizer`).

use std::sync::Arc;

use newton_backends::strata_poly::{DecodeBuffer, PromptCodec};
use newton_models::bpe::Bpe;

/// The pack's BPE, as the adapter's codec.
pub struct PackCodec {
    pub bpe: Arc<Bpe>,
}

impl PromptCodec for PackCodec {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.bpe.encode(text).map_err(|error| error.to_string())
    }

    fn id_bytes(&self, id: u32) -> Result<Vec<u8>, String> {
        self.bpe.token_bytes(id).map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_streaming_decode_holds_a_split_multibyte_character() {
        // A two-byte character split across two token ids must hold its
        // partial bytes until the rest arrives: the stream never shows a
        // replacement character the next token would have repaired.
        let mut decode = DecodeBuffer::default();
        assert_eq!(decode.push_bytes(&[0xC3]), "", "the partial byte holds");
        assert_eq!(decode.push_bytes(&[0xA9]), "é", "the held half completed the character");
        assert_eq!(decode.push_bytes(b"x"), "x");
        assert_eq!(decode.push_bytes(&[0xFF]), "\u{FFFD}", "invalid bytes go out lossily");
        assert_eq!(decode.push_bytes(b"y"), "y");
        assert_eq!(
            decode.push_bytes("é".as_bytes()),
            "é",
            "a complete sequence emits whole"
        );
    }
}
