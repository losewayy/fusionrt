// One record per activation row and K32 block, in increasing K order.
const uint Q4K_INT8_BLOCK = 32u;
const uint Q4K_INT8_QUANT_WORDS = Q4K_INT8_BLOCK / 4u;
const uint Q4K_INT8_SUM_WORD = Q4K_INT8_QUANT_WORDS;
const uint Q4K_INT8_SCALE_WORD = Q4K_INT8_SUM_WORD + 1u;
const uint Q4K_INT8_RECORD_WORDS = Q4K_INT8_SCALE_WORD + 1u;
