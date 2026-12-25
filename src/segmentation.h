#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

class KMeansModel
{
public:
    void fit(const cv::Mat &features, int k, int attempts, int maxIter,
             const std::vector<float> &weights);
    cv::Mat predict(const cv::Mat &features) const;
    cv::Mat predictMap(const cv::Mat &features, int height, int width) const;
    cv::Mat normalized(const cv::Mat &features) const;

private:
    cv::Mat centers_;
    cv::Mat mean_;
    cv::Mat stddev_;
    std::vector<float> weights_;
};

cv::Mat meanShiftFilter(const cv::Mat &bgr, int spatialRadius, int colorRadius);
cv::Mat samplePixels(const cv::Mat &features, int height, int width, int step);
cv::Mat majorityFilter(const cv::Mat &labels, int k, int window);
double silhouetteScore(const cv::Mat &normalizedFeatures,
                       const cv::Mat &labels, int k, int maxSamples);
