#pragma once
typedef enum { kTfLiteOk = 0, kTfLiteError = 1 } TfLiteStatus;
namespace tflite {
class MicroOpResolver { public: virtual ~MicroOpResolver() {} };
template <unsigned int tOpCount>
class MicroMutableOpResolver : public MicroOpResolver {
public:
    TfLiteStatus AddConv2D();
    TfLiteStatus AddDepthwiseConv2D();
    TfLiteStatus AddSoftmax();
    TfLiteStatus AddMul();
    TfLiteStatus AddQuantize();
    TfLiteStatus AddDequantize();
    TfLiteStatus AddReshape();
    TfLiteStatus AddAdd();
};
}
