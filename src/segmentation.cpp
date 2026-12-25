#include "segmentation.h"

#include <algorithm>
#include <cmath>
#include <random>

void KMeansModel::fit(const cv::Mat &features, int k, int attempts, int maxIter,
                      const std::vector<float> &weights)
{
    weights_ = weights;
    cv::reduce(features, mean_, 0, cv::REDUCE_AVG, CV_32F);
    cv::Mat squared, meanSq;
    cv::multiply(features, features, squared);
    cv::reduce(squared, meanSq, 0, cv::REDUCE_AVG, CV_32F);

    cv::Mat variance = meanSq - mean_.mul(mean_);
    cv::threshold(variance, variance, 0.0, 0.0, cv::THRESH_TOZERO);
    cv::sqrt(variance, stddev_);

    for (int j = 0; j < stddev_.cols; ++j)
    {
        if (stddev_.at<float>(0, j) < 1e-6f)
        {
            stddev_.at<float>(0, j) = 1.0f;
        }
    }

    cv::Mat data = normalized(features);
    cv::Mat labels;
    cv::TermCriteria criteria(
        cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, maxIter, 1e-4);

    cv::kmeans(data, k, labels, criteria, attempts, cv::KMEANS_PP_CENTERS, centers_);
}

cv::Mat KMeansModel::normalized(const cv::Mat &features) const
{
    cv::Mat meanRows, stdRows, out;
    cv::repeat(mean_, features.rows, 1, meanRows);
    cv::repeat(stddev_, features.rows, 1, stdRows);

    cv::subtract(features, meanRows, out);
    cv::divide(out, stdRows, out);

    for (int i = 0; i < out.rows; ++i)
    {
        float *row = out.ptr<float>(i);
        for (int j = 0; j < out.cols; ++j)
        {
            row[j] = row[j] * weights_[j];
        }
    }
    return out;
}

cv::Mat KMeansModel::predict(const cv::Mat &features) const
{
    cv::Mat data = normalized(features);
    cv::Mat labels(data.rows, 1, CV_32S);
    for (int i = 0; i < data.rows; ++i)
    {
        const float *row = data.ptr<float>(i);
        int bestCluster = 0;
        double bestDistance = 0.0;
        for (int c = 0; c < centers_.rows; c++)
        {
            const float *center = centers_.ptr<float>(c);
            double distance = 0.0;
            for (int j = 0; j < data.cols; ++j)
            {
                double diff = (double)row[j] - (double)center[j];
                distance = distance + diff * diff;
            }

            if (c == 0 || distance < bestDistance)
            {
                bestDistance = distance;
                bestCluster = c;
            }
        }
        labels.at<int>(i, 0) = bestCluster;
    }
    return labels;
}

cv::Mat KMeansModel::predictMap(const cv::Mat &features, int height, int width) const
{
    cv::Mat labels = predict(features);
    return labels.reshape(1, height).clone();
}

cv::Mat meanShiftFilter(const cv::Mat &bgr, int spatialRadius, int colorRadius)
{
    cv::Mat smoothed;
    cv::TermCriteria criteria(
        cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 5, 1.0);

    cv::pyrMeanShiftFiltering(bgr, smoothed, spatialRadius, colorRadius, 1, criteria);
    return smoothed;
}

cv::Mat samplePixels(const cv::Mat &features, int height, int width, int step)
{
    if (step < 1)
        step = 1;
    int count = 0;
    for (int y = 0; y < height; y += step)
    {
        for (int x = 0; x < width; x += step)
        {
            ++count;
        }
    }

    cv::Mat out(count, features.cols, CV_32F);
    int dstRow = 0;
    for (int y = 0; y < height; y += step)
    {
        for (int x = 0; x < width; x += step)
        {
            const float *src = features.ptr<float>(y * width + x);
            float *dst = out.ptr<float>(dstRow);
            for (int j = 0; j < features.cols; ++j)
            {
                dst[j] = src[j];
            }
            ++dstRow;
        }
    }
    return out;
}

cv::Mat majorityFilter(const cv::Mat &labels, int k, int window)
{
    if (window <= 1)
        return labels.clone();
    int radius = window / 2;
    cv::Mat out(labels.rows, labels.cols, CV_32S);
    std::vector<int> counts(k, 0);

    for (int y = 0; y < labels.rows; ++y)
    {
        int *dst = out.ptr<int>(y);

        for (int x = 0; x < labels.cols; ++x)
        {
            for (int c = 0; c < k; ++c)
                counts[c] = 0;

            for (int dy = -radius; dy <= radius; ++dy)
            {
                int yy = std::min(std::max(y + dy, 0), labels.rows - 1);
                const int *row = labels.ptr<int>(yy);
                for (int dx = -radius; dx <= radius; ++dx)
                {
                    int xx = std::min(std::max(x + dx, 0), labels.cols - 1);
                    int label = row[xx];
                    if (label >= 0 && label < k)
                        ++counts[label];
                }
            }

            int best = 0;
            for (int c = 1; c < k; ++c)
            {
                if (counts[c] > counts[best])
                    best = c;
            }
            dst[x] = best;
        }
    }
    return out;
}

double silhouetteScore(const cv::Mat &normalizedFeatures, const cv::Mat &labels,
                       int k, int maxSamples)
{
    if (normalizedFeatures.empty() || labels.empty() || k < 2)
        return 0.0;

    std::vector<std::vector<int>> byCluster(k);
    for (int i = 0; i < labels.rows; ++i)
    {
        int label = labels.at<int>(i, 0);
        if (label >= 0 && label < k)
            byCluster[label].push_back(i);
    }
    int perCluster = std::max(1, maxSamples / k);
    std::vector<int> sample;
    std::mt19937 rng(67);
    for (int c = 0; c < k; ++c)
    {
        std::vector<int> indices = byCluster[c];
        std::shuffle(indices.begin(), indices.end(), rng);

        int take = std::min((int)indices.size(), perCluster);
        for (int i = 0; i < take; ++i)
        {
            sample.push_back(indices[i]);
        }
    }

    int n = (int)sample.size();
    if (n < 3)
        return 0.0;

    std::vector<int> sampleLabels(n);
    std::vector<int> counts(k, 0);
    for (int i = 0; i < n; ++i)
    {
        sampleLabels[i] = labels.at<int>(sample[i], 0);
        ++counts[sampleLabels[i]];
    }
    std::vector<std::vector<double>> sum(n, std::vector<double>(k, 0.0));
    for (int i = 0; i < n; ++i)
    {
        const float *a = normalizedFeatures.ptr<float>(sample[i]);

        for (int j = i + 1; j < n; ++j)
        {
            const float *b = normalizedFeatures.ptr<float>(sample[j]);
            double squared = 0.0;
            for (int d = 0; d < normalizedFeatures.cols; ++d)
            {
                double diff = (double)a[d] - (double)b[d];
                squared = squared + diff * diff;
            }
            double distance = std::sqrt(squared);

            sum[i][sampleLabels[j]] += distance;
            sum[j][sampleLabels[i]] += distance;
        }
    }

    double total = 0.0;
    int valid = 0;

    for (int i = 0; i < n; ++i)
    {
        int own = sampleLabels[i];
        if (counts[own] <= 1)
            continue;
        double a = sum[i][own] / (counts[own] - 1);
        double b = -1.0;
        for (int c = 0; c < k; ++c)
        {
            if (c == own || counts[c] == 0)
                continue;
            double avg = sum[i][c] / counts[c];
            if (b < 0.0 || avg < b)
                b = avg;
        }
        if (b < 0.0)
            continue;

        double znam = std::max(a, b);
        double s = 0.0;
        if (znam > 1e-12)
            s = (b - a) / znam;
        total = total + s;
        ++valid;
    }

    if (valid == 0)
        return 0.0;
    return total / valid;
}
