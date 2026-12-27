// Bounded original CUDA arithmetic probe for independent F32 model rows.
// The C ABI accepts two to eight equal-width rows and vectors. It is not a
// quantized LLM executor and does not retain model state between calls.

#include <cuda_runtime.h>
#include <cmath>
#include <cstring>

namespace {
constexpr int kMaxModels = 8;
constexpr int kMaxWidth = 4096;
constexpr int kThreads = 256;

__global__ void dot_row(const float *row, const float *vector,
                        float *output, int width) {
    __shared__ float partial[kThreads];
    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int column = lane; column < width; column += kThreads) {
        sum += row[column] * vector[column];
    }
    partial[lane] = sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (lane == 0) output[0] = partial[0];
}

struct Slot {
    cudaStream_t stream = nullptr;
    float *device_row = nullptr;
    float *device_vector = nullptr;
    float *device_output = nullptr;
    float *host_row = nullptr;
    float *host_vector = nullptr;
    float *host_output = nullptr;
    bool drained = false;
};

void release_slot(Slot &slot) {
    if (slot.stream) cudaStreamDestroy(slot.stream);
    if (slot.device_row) cudaFree(slot.device_row);
    if (slot.device_vector) cudaFree(slot.device_vector);
    if (slot.device_output) cudaFree(slot.device_output);
    if (slot.host_row) cudaFreeHost(slot.host_row);
    if (slot.host_vector) cudaFreeHost(slot.host_vector);
    if (slot.host_output) cudaFreeHost(slot.host_output);
}
}  // namespace

extern "C" int plasma_f32_dots(const float *rows, const float *vectors,
                                int width, int models, float *results) {
    if (!rows || !vectors || !results || width < 1 || width > kMaxWidth ||
        models < 2 || models > kMaxModels) return -1;

    Slot slots[kMaxModels];
    const size_t row_bytes = static_cast<size_t>(width) * sizeof(float);
    cudaError_t error = cudaSuccess;
    for (int model = 0; model < models; ++model) {
        Slot &slot = slots[model];
        if ((error = cudaStreamCreateWithFlags(&slot.stream,
                                                cudaStreamNonBlocking)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_row), row_bytes)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_vector), row_bytes)) != cudaSuccess ||
            (error = cudaMalloc(reinterpret_cast<void **>(&slot.device_output), sizeof(float))) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_row), row_bytes)) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_vector), row_bytes)) != cudaSuccess ||
            (error = cudaMallocHost(reinterpret_cast<void **>(&slot.host_output), sizeof(float))) != cudaSuccess)
            break;

        std::memcpy(slot.host_row, rows + model * width, row_bytes);
        std::memcpy(slot.host_vector, vectors + model * width, row_bytes);
        if ((error = cudaMemcpyAsync(slot.device_row, slot.host_row, row_bytes,
                                     cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess ||
            (error = cudaMemcpyAsync(slot.device_vector, slot.host_vector, row_bytes,
                                     cudaMemcpyHostToDevice, slot.stream)) != cudaSuccess)
            break;
        dot_row<<<1, kThreads, 0, slot.stream>>>(
            slot.device_row, slot.device_vector, slot.device_output, width);
        if ((error = cudaGetLastError()) != cudaSuccess ||
            (error = cudaMemcpyAsync(slot.host_output, slot.device_output,
                                     sizeof(float), cudaMemcpyDeviceToHost,
                                     slot.stream)) != cudaSuccess)
            break;
    }

    // Drain every created stream, including a partially submitted transfer,
    // before copying results or releasing pinned sources. A failed drain
    // quarantines that slot until process exit.
    for (int model = 0; model < models; ++model) {
        Slot &slot = slots[model];
        if (slot.stream) {
            const cudaError_t drained = cudaStreamSynchronize(slot.stream);
            slot.drained = drained == cudaSuccess;
            if (error == cudaSuccess && drained != cudaSuccess) error = drained;
        }
    }
    if (error == cudaSuccess) {
        for (int model = 0; model < models; ++model) {
            if (!std::isfinite(slots[model].host_output[0])) {
                error = cudaErrorInvalidValue;
                break;
            }
        }
    }
    if (error == cudaSuccess) {
        for (int model = 0; model < models; ++model) {
            results[model] = slots[model].host_output[0];
        }
    }
    for (int model = 0; model < models; ++model) {
        if (slots[model].drained) release_slot(slots[model]);
    }
    return static_cast<int>(error);
}
