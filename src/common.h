#pragma once
#include <opencv2/opencv.hpp>

#include <filesystem>
#include <string>
#include <vector>

const int NUM_CLASSES = 5;
const int IGNORE_LABEL = 255;
const int IMG_SIZE = 256;

extern const char *CLASS_NAMES[NUM_CLASSES];
cv::Vec3b classColor(int id);

struct Sample
{
    std::filesystem::path imagePath;
    std::filesystem::path maskPath;
    std::string name;
    int tile = 0;
};

std::vector<Sample> loadSamples(const std::filesystem::path &datasetRoot);

cv::Mat readImage(const std::filesystem::path &path);
cv::Mat readMask(const std::filesystem::path &path);
cv::Mat colorizeClasses(const cv::Mat &classMap);
cv::Mat colorizeClusters(const cv::Mat &clusterMap, const std::vector<int> &clusterToClass);
