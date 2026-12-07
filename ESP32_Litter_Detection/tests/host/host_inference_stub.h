// PC test build only. Same interface as the TFLite Micro engine but NO neural network:
// the "litter probability" of a cell is simply its mean red value. It exists to test the
// protocol, buffers and post-processing on a PC; it says nothing about model accuracy.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "model_config.h"

class InferenceEngine {
public:
    bool fail_invoke = false;

    bool begin(const unsigned char* /*model_data*/, uint8_t* arena, size_t arena_size, const char* where) {
        arena_size_ = arena_size;
        if (!arena) {
            snprintf(status_, sizeof(status_), "tensor arena allocation failed (%u bytes)", static_cast<unsigned>(arena_size));
            return false;
        }
        ok_ = true;
        snprintf(status_, sizeof(status_), "HOST STUB - no neural network (arena in %s)", where);
        return true;
    }

    bool invoke() {
        if (!ok_ || fail_invoke) return false;
        const int S = MODEL_INPUT_SIZE, G = MODEL_GRID, C = MODEL_CELL;
        for (int gy = 0; gy < G; ++gy) {
            for (int gx = 0; gx < G; ++gx) {
                int sum = 0;
                for (int y = 0; y < C; ++y)
                    for (int x = 0; x < C; ++x) sum += input_[((gy * C + y) * S + gx * C + x) * 3] + 128;
                const int q_l = sum / (C * C) - 128;           // p = (q + 128) / 256
                output_[(gy * G + gx) * 2 + 1] = static_cast<int8_t>(q_l);
                output_[(gy * G + gx) * 2 + 0] = static_cast<int8_t>(-q_l - 1);
            }
        }
        return true;
    }

    int8_t* input_data() { return input_; }
    const int8_t* output_data() const { return output_; }
    bool ok() const { return ok_; }
    bool is_stub() const { return true; }
    const char* status() const { return status_; }
    int input_size() const { return MODEL_INPUT_SIZE; }
    int grid() const { return MODEL_GRID; }
    int classes() const { return MODEL_NUM_CLASSES; }
    int cell() const { return MODEL_CELL; }
    float in_scale() const { return 1.0f; }
    int32_t in_zero_point() const { return -128; }
    float out_scale() const { return 1.0f / 256.0f; }
    int32_t out_zero_point() const { return -128; }
    size_t arena_size() const { return arena_size_; }
    size_t arena_used() const { return 0; }

private:
    bool ok_ = false;
    char status_[96] = "not initialised";
    size_t arena_size_ = 0;
    int8_t input_[MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3] = {0};
    int8_t output_[MODEL_GRID * MODEL_GRID * MODEL_NUM_CLASSES] = {0};
};
