#pragma once
#include<stdlib.h>
#include<math.h>
#include<string.h> //for some memory functions

#define PI 3.14159265359

#define shapify(...) ((int[]){__VA_ARGS__})
#define indexify(...) ((int[]) {__VA_ARGS__})

typedef struct tensor_f32 {
    float* data;
    float* grad; //required for automatic differentiation later
    int* shape; //helpful for implementing embedding related functions
    int* strides;
    int ndim; //number of dimensions
    long long int size; //number of elements
} tensor_f32;

tensor_f32* tensor_f32_alloc(int* shape, int ndim) {
    tensor_f32* tensor = (tensor_f32*) malloc(sizeof(tensor_f32)); 
    if(tensor == NULL) {
    	return NULL;
    }
    
	tensor->ndim = ndim;
	tensor->shape = (int*) calloc(ndim, sizeof(int));
	memcpy(tensor->shape, shape, sizeof(int) * ndim);
	
    //we will go from ndim - 1 to 0, incrementally multiplying for the stride
    //stride[i] = product of shape array elements from i + 1 to the end
	//ndim = length of shape array

	long long int size = 1;
	tensor->strides = (int*) malloc(sizeof(int) * ndim);
	for(int index = 0; index < ndim; index++) size *= shape[index];
	tensor->size = size;
	
	tensor->data = (float*) calloc(tensor->size, sizeof(float));
	tensor->grad = (float*) calloc(tensor->size, sizeof(float));

	int product = 1;
	for(int index = ndim - 1; index >= 0; index--) {
		tensor->strides[index] = product;
		product *= tensor->shape[index];
	}
    return tensor;
}

void tensor_f32_free(tensor_f32* tensor) {
    free(tensor->data);
    free(tensor->grad);
    free(tensor->shape);
    free(tensor->strides);
    free(tensor);
}

float* tensor_f32_get(tensor_f32* tensor, int* indices) {
    long long int offset = 0;
    for(int index = 0; index < tensor->ndim; index++) {
        offset += indices[index] * tensor->strides[index];
    }
    return &tensor->data[offset];
}

tensor_f32* tensor_f32_matmul2D(tensor_f32* A, tensor_f32* B) {
    //here we assume A->shape[1] == B->shape[0]
    tensor_f32* C = tensor_f32_alloc(shapify(A->shape[0], B->shape[1]), 2);
    
    for(int i = 0; i < A->shape[0]; i++){
        for(int j = 0; j < B->shape[1]; j++) {
            float sum = 0.0f;
            for(int k = 0; k < A->shape[1]; k++) {
                int a_idx = i * A->strides[0] + k * A->strides[1];
                int b_idx = k * B->strides[0] + j * B->strides[1];
                sum += A->data[a_idx] * B->data[b_idx];
            }
            int c_index = i * C->strides[0] + j * C->strides[1];
            C->data[c_index] = sum;
        }
    }
    
    return C;
}

void tensor_f32_fill_rand(tensor_f32* tensor) {
    float scale = 0.2f, offset = 0.1f;
    for(int index = 0; index < tensor->size; index++) {
        tensor->data[index] = ((float) rand() / (RAND_MAX + 1.0f)) * scale + offset;
    }
}

void tensor_f32_zero_grad(tensor_f32* tensor) {
    memset(tensor->grad, 0, tensor->size * sizeof(float));
}

void tensor_f32_softmax1D(tensor_f32* tensor) {
    float max_val = tensor->data[0];
    //safe softmax
    for(int index = 0; index < tensor->size; index++) max_val = (max_val < tensor->data[index]) ? tensor->data[index] : max_val;
    float sum = 0.0f;
    for(int index = 0; index < tensor->size; index++) {
        tensor->data[index] = expf(tensor->data[index] - max_val);
        sum += tensor->data[index];
    }
    for(int index = 0; index < tensor->size; index++) tensor->data[index] /= sum;
}

void tensor_f32_step(tensor_f32* t, float learning_rate) {
    for (int i = 0; i < t->size; i++) {
        t->data[i] -= learning_rate * t->grad[i];
    }
}

float tensor_f32_cross_entropy_backward(tensor_f32* probs, int target_idx) {
    float loss = -logf(probs->data[target_idx]);

    for (int i = 0; i < probs->size; i++) {
        float target = (i == target_idx) ? 1.0f : 0.0f;
        probs->grad[i] = probs->data[i] - target;
    }
    return loss;
}

