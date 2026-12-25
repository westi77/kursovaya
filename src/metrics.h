#pragma once
#include <opencv2/opencv.hpp>

#include <vector>

struct Metrics
{
    double pixelAccuracy = 0.0;
    double meanIoU = 0.0;
    double macroF1 = 0.0;
    double kappa = 0.0;
    std::vector<double> iou;
    std::vector<double> f1;
};

cv::Mat confusionMatrix(const cv::Mat &gtClasses,
                        const cv::Mat &predictedClusters, 
                        int k);

std::vector<int> matchClusters(const cv::Mat &confusion, int numClasses);
Metrics calcMetrics(const cv::Mat &confusion,
                    const std::vector<int> &clusterToClass,
                    int numClasses);
