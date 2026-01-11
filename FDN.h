/*
  ==============================================================================

    FDN.h
    Created: 11 Jan 2026 1:11:21pm
    Author:  Adi

  ==============================================================================
*/

#pragma once
#include <vector>
#include "CircularBuffer.h"

//class delayLine {
//public:
//    delayLine() = default;
//
//    void setSize(int bufferSize = 10000) {
//        Buffer.setSize(bufferSize);
//        Buffer.clear();
//    }
//
//    float read(int delayIdx) {
//        return Buffer.read(delayIdx);
//    }
//
//    void write(float inputValue) {
//        Buffer.write(inputValue);
//    }
//
//private:
//    CircularBuffer Buffer;
//};


class LowPassFilter {
public:
    LowPassFilter() = default;

    void prepare(int maxSampleSize) {
        yBuffer.setSize(maxSampleSize);
        yBuffer.clear();
    }

    float process(float x_n, float g) {
        // Read previous output (1 sample delay)
        float y_n_1 = yBuffer.read(1);

        // One-pole lowpass
        float y_n = (1.0f - g) * x_n + g * y_n_1;

        // Write current output
        yBuffer.write(y_n);

        return y_n;
    }

    void clear() {
        yBuffer.clear();
    }

private:
    CircularBuffer yBuffer;
};


class FDN {
public:
    FDN() = default;

    void setDelayLines(int numLines) {
        buffers.resize(numLines);
        gainNumbers.resize(numLines, 0.5f);
        createHadamardMatrix(numLines);
        delayOutputs.resize(numLines, 0.0f);
        feedbackPath.resize(numLines, 0.0f);

    }

    void setIndiDelaySizes(const std::vector<int>& bufferSizes) {
        this->bufferSizes = bufferSizes;
        for (int i{ 0 }; i < bufferSizes.size(); i++) {
            buffers[i].setSize(bufferSizes[i]);
        }
    }

    void setDelayNumbers(const std::vector<int>& delayNumbers) {
        this->delayNumbers = delayNumbers;
    }

    void setGainNumbers(const std::vector<float>& gainNumbers) {
        this->gainNumbers = gainNumbers;
    }

    float process(float x_n) {

        //forward-pass through the buffers/delayLines

        size_t N = buffers.size();

        for (int i{ 0 }; i < buffers.size(); i++) {
           delayOutputs[i] = gainNumbers[i] * buffers[i].read(delayNumbers[i]);

        }

        // maybe we can use eigen3 for matrix multiplication, or maybe its not even needed.

        // code for matrix multiplication
        std::fill(feedbackPath.begin(), feedbackPath.end(), 0.0f);

        for (int i = 0; i < N; i++) {
            feedbackPath[i] = 0.0f;
            for (int j = 0; j < N; j++) {
                // Row 'i' dot product with Vector
                feedbackPath[i] += mixingMatrix[i][j] * delayOutputs[j];

            }
        }

        // code for writing back to the delaylines

        for (int i = 0; i < N; i++) {
            // The signal entering the delay line is Input + Feedback
            float sampleToWrite = x_n + feedbackPath[i];

            buffers[i].write(sampleToWrite);
        }

        // code for returning the output sample

        float outputSample = 0.0f;
        for (int i = 0; i < N; i++) {
            outputSample += delayOutputs[i];
        }

        return outputSample * (1.0f / N);

    }

    void generateHadamardMatrix(int n, int startRow, int startCol, int sign) {
        // Base case: if we are down to a 1x1 block
        if (n == 1) {
            mixingMatrix[startRow][startCol] = (float)sign;
            return;
        }

        int half = n / 2;

        // Top-Left: Positive Copy
        generateHadamardMatrix(half, startRow, startCol, sign);

        // Top-Right: Positive Copy
        generateHadamardMatrix(half, startRow, startCol + half, sign);

        // Bottom-Left: Positive Copy
        generateHadamardMatrix(half, startRow + half, startCol, sign);

        // Bottom-Right: NEGATIVE Copy (This is the trick!)
        generateHadamardMatrix(half, startRow + half, startCol + half, -sign);
    }

    // Wrapper to call it easily
    void createHadamardMatrix(int size) {
        // Resize your matrix first
        mixingMatrix.assign(size, std::vector<float>(size));

        // Generate the raw 1/-1 values
        generateHadamardMatrix(size, 0, 0, 1);

        // IMPORTANT: Normalization
        // A raw Hadamard matrix increases gain. We must scale it down.
        // The scaling factor is 1 / sqrt(size). 
        // For size 8, sqrt(8) is approx 2.828. 1/2.828 = 0.353
        float scalingFactor = 1.0f / std::sqrt((float)size);

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                mixingMatrix[i][j] *= scalingFactor;
            }
        }
    }

private:
    std::vector<CircularBuffer> buffers;
    std::vector<std::vector<float>> mixingMatrix;
    std::vector<int> bufferSizes;
    std::vector<int> delayNumbers;
    std::vector<float> gainNumbers;
    std::vector<float> delayOutputs;
    std::vector<float> feedbackPath;

};
