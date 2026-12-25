#include "metrics.h"
#include "common.h"

#include <algorithm>
#include <cmath>

struct Candidate
{
    double count;
    int cluster;
    int classId;
};

cv::Mat confusionMatrix(const cv::Mat &gtClasses,
                        const cv::Mat &predictedClusters, int k)
{
    cv::Mat confusion = cv::Mat::zeros(k, NUM_CLASSES, CV_64F);

    for (int y = 0; y < gtClasses.rows; ++y)
    {
        const uchar *gt = gtClasses.ptr<uchar>(y);
        const int *pred = predictedClusters.ptr<int>(y);
        for (int x = 0; x < gtClasses.cols; x++)
        {
            int g = gt[x];
            int p = pred[x];
            if (g < NUM_CLASSES && p >= 0 && p < k)
            {
                confusion.at<double>(p, g) += 1.0;
            }
        }
    }
    return confusion;
}

std::vector<int> matchClusters(const cv::Mat &confusion, int numClasses)
{
    int k = confusion.rows;
    std::vector<int> mapping(k, 0);

    if (k == numClasses)
    {
        std::vector<int> permutation(numClasses);
        for (int i = 0; i < numClasses; ++i)
            permutation[i] = i;

        double bestScore = -1.0;
        do
        {
            double score = 0.0;
            for (int cluster = 0; cluster < k; ++cluster)
            {
                score += confusion.at<double>(cluster, permutation[cluster]);
            }
            if (score > bestScore)
            {
                bestScore = score;
                mapping = permutation;
            }
        } while (std::next_permutation(permutation.begin(), permutation.end()));

        return mapping;
    }
    std::vector<Candidate> candidates;
    for (int cluster = 0; cluster < k; ++cluster)
    {
        for (int c = 0; c < numClasses; ++c)
        {
            Candidate cand;
            cand.count = confusion.at<double>(cluster, c);
            cand.cluster = cluster;
            cand.classId = c;
            candidates.push_back(cand);
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &a, const Candidate &b)
              { return a.count > b.count; });

    std::vector<int> clusterMap(k, -1);
    std::vector<int> classUsed(numClasses, 0);

    for (int i = 0; i < (int)candidates.size(); ++i)
    {
        const Candidate &cand = candidates[i];
        if (clusterMap[cand.cluster] != -1 || classUsed[cand.classId] != 0)
            continue;
        clusterMap[cand.cluster] = cand.classId;
        classUsed[cand.classId] = 1;
    }
    for (int cluster = 0; cluster < k; ++cluster)
    {
        if (clusterMap[cluster] != -1)
            continue;

        int bestClass = 0;
        for (int c = 1; c < numClasses; ++c)
        {
            if (confusion.at<double>(cluster, c) >
                confusion.at<double>(cluster, bestClass))
            {
                bestClass = c;
            }
        }
        clusterMap[cluster] = bestClass;
    }

    return clusterMap;
}

Metrics calcMetrics(const cv::Mat &confusion,
                    const std::vector<int> &clusterToClass,
                    int numClasses)
{
    int k = confusion.rows;

    Metrics result;
    result.iou.assign(numClasses, -1.0);
    result.f1.assign(numClasses, -1.0);

    double total = 0.0;
    for (int cluster = 0; cluster < k; ++cluster)
    {
        for (int c = 0; c < numClasses; ++c)
        {
            total += confusion.at<double>(cluster, c);
        }
    }
    if (total <= 0.0)
        return result;

    std::vector<double> gtCount(numClasses, 0.0);
    std::vector<double> predCount(numClasses, 0.0);
    std::vector<double> truePositive(numClasses, 0.0);

    for (int cluster = 0; cluster < k; ++cluster)
    {
        int mapped = clusterToClass[cluster];
        for (int c = 0; c < numClasses; ++c)
        {
            double value = confusion.at<double>(cluster, c);
            gtCount[c] += value;

            if (mapped >= 0 && mapped < numClasses)
            {
                predCount[mapped] += value;
                if (mapped == c)
                    truePositive[c] += value;
            }
        }
    }

    double correct = 0.0;
    for (int c = 0; c < numClasses; ++c)
    {
        correct += truePositive[c];
        double fp = predCount[c] - truePositive[c];
        double fn = gtCount[c] - truePositive[c];

        if (truePositive[c] + fp + fn > 0.0)
        {
            result.iou[c] = truePositive[c] / (truePositive[c] + fp + fn);
        }
        if (gtCount[c] > 0.0)
        {
            result.f1[c] = 2.0 * truePositive[c] / (2.0 * truePositive[c] + fp + fn);
        }
    }
    result.pixelAccuracy = correct / total;

    double iouSum = 0.0, f1Sum = 0.0;
    int iouCount = 0, f1Count = 0;
    for (int c = 0; c < numClasses; ++c)
    {
        if (result.iou[c] >= 0.0)
        {
            iouSum += result.iou[c];
            ++iouCount;
        }
        if (result.f1[c] >= 0.0)
        {
            f1Sum += result.f1[c];
            ++f1Count;
        }
    }
    if (iouCount > 0)
        result.meanIoU = iouSum / iouCount;
    if (f1Count > 0)
        result.macroF1 = f1Sum / f1Count;
    double expected = 0.0;
    for (int c = 0; c < numClasses; ++c)
    {
        expected += predCount[c] * gtCount[c];
    }
    expected = expected / (total * total);

    if (std::abs(1.0 - expected) < 1e-12)
    {
        result.kappa = 0.0;
    }
    else
    {
        result.kappa = (result.pixelAccuracy - expected) / (1.0 - expected);
    }

    return result;
}
