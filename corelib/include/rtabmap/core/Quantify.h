#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <iostream>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#pragma pack(push, 1)  // 禁用填充字节
// 特征批次头结构
struct FeatureHeader {
    uint64_t timestamp;     // 时间戳(微秒)
    uint32_t frame_number;  // 帧序列号
    int32_t kpts_count;     // 关键点数量
    int32_t desc_dim;       // 描述符维度
    float extract_time;     // 提取耗时，包括亚像素优化(ms)
    float min_response;     // 最小置信度
    float max_response;     // 最大置信度
    float avg_response;     // 平均置信度
};
#pragma pack(pop)  // 恢复默认对齐

class FeatureSaver {
private:
    std::string data_file;
    std::string stats_file;
    int frame_counter;
public:
    FeatureSaver(const std::string& base_path, const std::string& featureType, const int& frame_counter_): frame_counter(frame_counter_) {
        // 1. 准备文件路径
        data_file = base_path + "/" + featureType + ".bin";
        stats_file = base_path + "/" + featureType + ".csv";
        
        // 初始化统计文件头
        std::ofstream stats(data_file, std::ios::app);
        if(stats.tellp() == 0) {
            stats << "时间戳,帧序列号,提取耗时，包括亚像素优化(ms),关键点数量,描述符维度,"
                  << "最小置信度,最大置信度,平均置信度,data_offset\n";
        }
    }

    int save(const std::vector<cv::KeyPoint>& keypoints,
             const cv::Mat& descriptors,
             float extract_time) {
        std::cout << "Saving frame #" << frame_counter << "\n";
        std::cout << "Keypoint count: " << keypoints.size() << "\n";
        std::cout << "Descriptor size: " << descriptors.size() << "\n";
        
        // 1. 计算统计量
        FeatureHeader header{};
        header.timestamp = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        header.frame_number = frame_counter++;
        header.kpts_count = keypoints.size();
        header.desc_dim = descriptors.empty() ? 0 : descriptors.cols;
        header.extract_time = extract_time;
        
        float sum_resp = 0;
        header.min_response = std::numeric_limits<float>::max();
        header.max_response = std::numeric_limits<float>::lowest();
        for(const auto& kp : keypoints) {
            sum_resp += kp.response;
            header.min_response = std::min(header.min_response, kp.response);
            header.max_response = std::max(header.max_response, kp.response);
        }
        header.avg_response = keypoints.empty() ? 0 : sum_resp / keypoints.size();

        // 2. 写入二进制数据文件
        std::ofstream data(data_file, std::ios::app | std::ios::binary);
        if (!data.is_open()) {
            std::cerr << "[ERROR] Failed to open file: " << data_file << std::endl;
            return frame_counter;
        }
        const auto data_offset = data.tellp(); // 记录数据起始位置
        
        // 写入头信息
        data.write(reinterpret_cast<const char*>(&header), sizeof(FeatureHeader));

        // 关键点为空时写入占位数据
        if (keypoints.empty()) {
            float empty_kpt_data[3] = {0.0f, 0.0f, 0.0f};
            data.write(reinterpret_cast<const char*>(empty_kpt_data), sizeof(empty_kpt_data));
        } else {
            for (const auto& kp : keypoints) {
                const float buf[3] = {kp.pt.x, kp.pt.y, kp.response};
                data.write(reinterpret_cast<const char*>(buf), sizeof(buf));
            }
        }

        // 描述符为空时写入占位数据
        if (!descriptors.empty()) {
            // std::cerr << "Writing descriptors: " << descriptors.rows << "x" << descriptors.cols 
            //           << ", type=" << descriptors.type() << "\n";
            std::cout << "Writing descriptors: " << descriptors.rows << "x" << descriptors.cols << "\n";
            
            // 确保数据格式正确
            if (descriptors.type() != CV_32F) {
                std::cerr << "[WARNING] Converting descriptors to CV_32F before saving\n";
                cv::Mat convertedDescriptors;
                descriptors.convertTo(convertedDescriptors, CV_32F);
                data.write(reinterpret_cast<const char*>(convertedDescriptors.data), 
                           convertedDescriptors.total() * convertedDescriptors.elemSize());
            } else {
                data.write(reinterpret_cast<const char*>(descriptors.data), 
                           descriptors.total() * descriptors.elemSize());
            }
        } else {
            std::cerr << "[WARNING] Descriptors are empty, writing placeholder\n";
            cv::Mat emptyDesc = cv::Mat::zeros(1, header.desc_dim, CV_32F);
            data.write(reinterpret_cast<const char*>(emptyDesc.data), emptyDesc.total() * emptyDesc.elemSize());
        }

        // 3. 记录统计信息
        std::ofstream stats(stats_file, std::ios::app);
        if (!stats.is_open()) {
            std::cerr << "[ERROR] Failed to open file: " << stats_file << std::endl;
            return frame_counter;
        }
        stats << header.timestamp << "," 
              << header.frame_number << ","
              << header.extract_time << ","
              << header.kpts_count << ","
              << header.desc_dim << ","
              << header.min_response << ","
              << header.max_response << ","
              << header.avg_response << ","
              << data_offset << "\n";

        return frame_counter;
    }
};