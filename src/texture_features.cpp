#include "texture_features.h"

FeatureExtractor::FeatureExtractor(bool useTexture) : useTexture_(useTexture)
{
    names_ = {"L", "a", "b"};
    if (!useTexture_)
        return;

    names_.push_back("L_mean9");
    names_.push_back("a_mean9");
    names_.push_back("b_mean9");
    const double lambdas[2] = {8.0, 16.0};
    for (double lambda : lambdas)
    {
        for (int i = 0; i < 4; i++)
        {
            double theta = CV_PI * i / 4;
            cv::Mat kernel = cv::getGaborKernel(
                cv::Size(GABOR_KSIZE, GABOR_KSIZE), GABOR_SIGMA, theta,
                lambda, GABOR_GAMMA, 0.0, CV_32F);
            kernels_.push_back(kernel);
            names_.push_back(
                "gabor_l" + std::to_string((int)lambda) + "_t" + std::to_string(i));
        }
    }
    names_.push_back("local_std");
}

cv::Mat FeatureExtractor::extract(const cv::Mat &bgr) const
{
    cv::Mat lab;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    lab.convertTo(lab, CV_32F);

    std::vector<cv::Mat> channels;
    cv::split(lab, channels);
    if (useTexture_)
    {
        for (int c = 0; c < 3; c++)
        {
            cv::Mat mean;
            cv::boxFilter(channels[c], mean, CV_32F,
                          cv::Size(LOCAL_COLOR_WIN, LOCAL_COLOR_WIN),
                          cv::Point(-1, -1), true, cv::BORDER_REFLECT);
            channels.push_back(mean);
        }
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        gray.convertTo(gray, CV_32F, 1.0 / 255.0);

        for (const cv::Mat &kernel : kernels_)
        {
            cv::Mat response, squared, energy;
            cv::filter2D(gray, response, CV_32F, kernel);
            cv::multiply(response, response, squared);
            cv::boxFilter(squared, energy, CV_32F,
                          cv::Size(ENERGY_WIN, ENERGY_WIN),
                          cv::Point(-1, -1), true, cv::BORDER_REFLECT);
            cv::sqrt(energy, energy);
            channels.push_back(energy);
        }
        cv::Mat mean, meanSq, variance, sigma;
        cv::Size win(LOCAL_STD_WIN, LOCAL_STD_WIN);
        cv::boxFilter(gray, mean, CV_32F, win,
                      cv::Point(-1, -1), true, cv::BORDER_REFLECT);
        cv::boxFilter(gray.mul(gray), meanSq, CV_32F, win,
                      cv::Point(-1, -1), true, cv::BORDER_REFLECT);

        variance = meanSq - mean.mul(mean);
        cv::threshold(variance, variance, 0.0, 0.0, cv::THRESH_TOZERO);
        cv::sqrt(variance, sigma);
        channels.push_back(sigma);
    }
    cv::Mat map;
    cv::merge(channels, map);
    return map.reshape(1, map.rows * map.cols);
}
