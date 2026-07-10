#pragma once

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OrtMaskSession OrtMaskSession;

OrtMaskSession* ort_mask_create(const char* model_path, char* error, int error_size);
void ort_mask_destroy(OrtMaskSession* session);

int ort_mask_input_size(const OrtMaskSession* session);
int ort_mask_det_count(const OrtMaskSession* session);
int ort_mask_proto_count(const OrtMaskSession* session);
int ort_mask_uses_cuda(const OrtMaskSession* session);

typedef struct OrtMaskRunTimings {
    double create_input_tensor_ms;
    double session_run_ms;
    double copy_outputs_ms;
} OrtMaskRunTimings;

int ort_mask_run(OrtMaskSession* session,
                 const float* nchw_input,
                 float* det_output,
                 int det_capacity,
                 float* proto_output,
                 int proto_capacity,
                 char* error,
                 int error_size,
                 OrtMaskRunTimings* timings);

#ifdef __cplusplus
}
#endif
