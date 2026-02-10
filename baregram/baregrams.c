#include "libaremetallica/tensors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <math.h>

int char_to_idx(char c) {
    if (c >= 'a' && c <= 'z') return c - 'a';
    if (c == ' ') return 26;
    return -1;
}

char idx_to_char(int i) {
    if (i >= 0 && i < 26) return i + 'a';
    return ' ';
}

int* load_and_sanitize(const char* filename, long* out_size) {
    FILE* f = fopen(filename, "r");
    if (!f) {
        printf("Error: Could not open file %s\n", filename);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    int* data = (int*) malloc(fsize * sizeof(int));
    long count = 0;
    int c;
    while ((c = fgetc(f)) != EOF) {
        int idx = char_to_idx(tolower(c));
        if (idx != -1) data[count++] = idx;
    }
    fclose(f);
    *out_size = count;
    return data;
}

//softmax of a single row, after fetching from the table
void get_probs(float* row, float* probs, int size) {
    float max_v = -INFINITY;
    for (int i = 0; i < size; i++) if (row[i] > max_v) max_v = row[i];
    float sum = 0;
    for (int i = 0; i < size; i++) {
        probs[i] = expf(row[i] - max_v);
        sum += probs[i];
    }
    for (int i = 0; i < size; i++) probs[i] /= sum;
}

//multinomial sampling to add same randomness in the generated output
int sample(float* probs, int size) {
    float r = (float)rand() / (float)RAND_MAX;
    float cumulative = 0.0f;
    for (int i = 0; i < size; i++) {
        cumulative += probs[i];
        if (r <= cumulative) return i;
    }
    return size - 1;
}

int fast_atoi(const char *str) {
    int val = 0;
    while (*str) {
        val = val * 10 + (*str++ - '0');
    }
    return val;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <filename.txt> <num_epochs>\n", argv[0]);
        return 1;
    }

    srand(time(NULL));
    long data_size;
    int* data = load_and_sanitize(argv[1], &data_size);
    if (!data) return 1;

    tensor_f32* W = tensor_f32_alloc(shapify(27, 27), 2);
    tensor_f32_fill_rand(W);

    float lr = 0.99f;
    int num_epochs = fast_atoi(argv[2]);
    for (int epoch = 0; epoch < num_epochs; epoch++) {
        float loss = 0;
        for (long i = 0; i < data_size - 1; i++) {
            int curr = data[i];
            int next = data[i + 1];
            float* row = W->data + (curr * W->strides[0]);
            float probs[27];
            get_probs(row, probs, 27);
            loss += -logf(probs[next] + 1e-9f);
            for (int j = 0; j < 27; j++) {
                float target = (j == next) ? 1.0f : 0.0f;
                row[j] -= lr * (probs[j] - target);
            }
        }
        printf("Epoch %d, Loss: %f\n", epoch, loss / data_size);
    }

    char* prompt = (char*) malloc(sizeof(char) * 100);
    printf("Enter a prompt (last char counts): ");
    scanf("%s", prompt);
    
    printf("\nPrompt: %s\nGenerated: ", prompt);
    int current = char_to_idx(tolower(prompt[strlen(prompt) - 1]));
    if (current == -1) current = 26; // Default to space if prompt ends weirdly

    for (int i = 0; i < 20; i++) {
        float probs[27];
        get_probs(W->data + (current * W->strides[0]), probs, 27);
        int next = sample(probs, 27);
        printf("%c", idx_to_char(next));
        current = next;
    }
    printf("\n");

    free(prompt);
    free(data);
    tensor_f32_free(W);
    return 0;
}