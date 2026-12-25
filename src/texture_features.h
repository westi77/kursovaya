#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

const double GABOR_SIGMA = 4.0;
const double GABOR_GAMMA = 0.5;
const int GABOR_KSIZE = 31;
const int LOCAL_COLOR_WIN = 9;
const int ENERGY_WIN = 9;
const int LOCAL_STD_WIN = 7;

class FeatureExtractor
{
public:
    explicit FeatureExtractor(bool useTexture);
    cv::Mat extract(const cv::Mat &bgr) const;

    int dims() const { return (int)names_.size(); }
    const std::vector<std::string> &names() const { return names_; }

private:
    bool useTexture_;
    std::vector<cv::Mat> kernels_;
    std::vector<std::string> names_;
};
