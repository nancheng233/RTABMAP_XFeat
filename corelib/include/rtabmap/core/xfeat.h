#ifdef slots
#undef slots
#endif

#pragma once
#include <torch/torch.h>
#include <ATen/ATen.h>
#include <torch/nn/functional/vision.h>
#include <vector>
#include <string>
#include "rtabmap/core/interpolator.h"
#include "rtabmap/core/model.h"
// 使用 at::indexing::Slice 方便索引操作
using at::indexing::Slice;


class XFeatImpl : public torch::nn::Module {
private:
    torch::DeviceType device_;
    XFeatModel net_{nullptr};
    int64_t top_k_;
    float detection_threshold_;
    InterpolateSparse2d interpolator_{"bicubic"};
    InterpolateSparse2d nearest_{"nearest"};
    InterpolateSparse2d bilinear_{"bilinear"};

public:
    XFeatImpl(bool cuda = false, 
              const std::string& weights = "/home/nan_cheng/Desktop/rtabmap/xfeat/weights/xfeat.pt", 
              int64_t top_k = 65536,
              float detection_threshold = 0.05) {
                top_k_ = top_k;
                detection_threshold_ = detection_threshold;

                // 设置设备
                device_ = cuda && torch::cuda::is_available() ? at::kCUDA : at::kCPU;
                    
                // 初始化模型
                net_ = register_module("net", XFeatModel());
                net_->eval();
                net_->to(device_);
                    
                // 加载权重
                if (!weights.empty()) {
                    std::cout << "Loading weights from: " << weights << std::endl;
                    torch::load(net_, weights);
                }
              }


    std::tuple<torch::Tensor, float, float> preprocess_tensor(torch::Tensor x) {
        // 如果输入是 CPU 张量且可能来自 NumPy
        if (x.device() == torch::kCPU && !x.is_floating_point()) {
            // 可能是来自 NumPy 的整型张量，转换为浮点型
            x = x.to(torch::kFloat32);
        }
        
        // 处理不同维度输入
        if (x.dim() == 2) {
            // (H, W) -> (1, 1, H, W)
            x = x.unsqueeze(0).unsqueeze(0);
        } 
        else if (x.dim() == 3) {
            // 检查通道位置
            if (x.size(0) <= 4) {
                // (C, H, W) -> (1, C, H, W)
                x = x.unsqueeze(0);
            } else {
                // (H, W, C) -> 转换为 (C, H, W) 再添加批次维度
                x = x.permute({2, 0, 1}).unsqueeze(0);
            }
        }
        
        // 确保最终为 4D 张量 [B, C, H, W]
        if (x.dim() != 4) {
            throw std::runtime_error("Input tensor needs to be in (B,C,H,W) format after conversion");
        }
        
        // 转换为浮点类型并移至设备
        x = x.to(device_).to(torch::kFloat32);
        
        // 转换为浮点类型并移至设备
        x = x.to(device_).to(torch::kFloat32);
        
        // 获取原始尺寸
        int64_t H = x.size(-2);
        int64_t W = x.size(-1);
        
        // 计算可被32整除的新尺寸
        int64_t _H = (H / 32) * 32;
        int64_t _W = (W / 32) * 32;
        float rh = static_cast<float>(H) / _H;
        float rw = static_cast<float>(W) / _W;
        
        // 双线性插值调整尺寸
        auto options = torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>{_H, _W})
            .mode(torch::kBilinear)
            .align_corners(false);
        
        x = torch::nn::functional::interpolate(x, options);
        return {x, rh, rw};
    }

    torch::Tensor get_kpts_heatmap(torch::Tensor kpts, float softmax_temp = 1.0) {
        auto scores = torch::softmax(kpts * softmax_temp, 1).slice(1, 0, 64);
        auto sizes = scores.sizes();
        
        // 重塑为热图
        auto heatmap = scores.permute({0, 2, 3, 1})
                        .reshape({sizes[0], sizes[2], sizes[3], 8, 8})
                        .permute({0, 1, 3, 2, 4})
                        .reshape({sizes[0], 1, sizes[2] * 8, sizes[3] * 8});
        return heatmap;
    }


    torch::Tensor NMS(torch::Tensor x, float threshold, int64_t kernel_size) {
        int B = x.size(0);
        int pad = kernel_size / 2;

        // 局部最大池化
        torch::Tensor local_max = torch::max_pool2d(x, kernel_size, 1, pad);

        // 找到非极大值抑制后的兴趣点
        torch::Tensor pos = (x == local_max) & (x > threshold);
        
        std::vector<torch::Tensor> pos_batched;
        for (int b = 0; b < B; ++b) {
            torch::Tensor nonzero_indices = pos[b].nonzero();
            
            // 获取 (x, y) 坐标
            torch::Tensor xy = nonzero_indices.slice(1, 1, 3).flip({1});

            pos_batched.push_back(xy);
        }

        // 计算填充大小
        int64_t pad_val = 0;
        for (const auto& item : pos_batched) {
            pad_val = std::max(pad_val, item.size(0));
        }

        // 构建 (B, N, 2) 的张量
        torch::Tensor pos_tensor = torch::zeros({B, pad_val, 2}, torch::kLong);
        for (int b = 0; b < B; ++b) {
            pos_tensor.index_put_({b, torch::indexing::Slice(0, pos_batched[b].size(0))}, pos_batched[b]);
        }

        return pos_tensor.to(x.device());
    }


    std::tuple<torch::Tensor, torch::Tensor> detectAndCompute(torch::Tensor x) {
        // 预处理
        auto [x_preprocessed, rh, rw] = preprocess_tensor(x);
        // int B = x_preprocessed.size(0);
        int _H1 = x_preprocessed.size(-2);
        int _W1 = x_preprocessed.size(-1);
        
        // 禁用梯度计算
        torch::NoGradGuard no_grad;
        
        // 前向传播
        auto [M1, K1, H1] = net_->forward(x_preprocessed);

        M1 = torch::nn::functional::normalize(M1, torch::nn::functional::NormalizeFuncOptions().dim(1));

        // 获取关键点热图
        auto K1h = get_kpts_heatmap(K1);
        
        // NMS 提取关键点
        auto mkpts = NMS(K1h, detection_threshold_, 5);
        
        // 计算可靠性分数
        auto scores = (nearest_.forward(K1h, mkpts, _H1, _W1) * 
                    bilinear_.forward(H1, mkpts, _H1, _W1)).squeeze(-1);
        
        // 标记无效点
        auto invalid_mask = (mkpts.index({Slice(), Slice(), 0}) == 0) & 
                            (mkpts.index({Slice(), Slice(), 1}) == 0);
        // scores.index_put_({invalid_mask}, -1);
        scores.index_put_({invalid_mask.unsqueeze(1)}, -1);

        // 选择 top-k 特征
        // 对 scores 进行降序排序，并得到排序索引
        auto idxs = torch::argsort(scores, -1, /* descending=*/ true);
        // 由于 scores 原始形状可能为 [B, 1, N]，将其 squeeze 到 [B, N]
        auto idxs_squeezed = idxs.squeeze(1);
        // 分别对 mkpts 的 x、y 分量用 gather 提取 top_k 个关键点
        auto mkpts_x = torch::gather(mkpts.index({Slice(), Slice(), 0}), -1, idxs_squeezed).slice(1, 0, top_k_);
        auto mkpts_y = torch::gather(mkpts.index({Slice(), Slice(), 1}), -1, idxs_squeezed).slice(1, 0, top_k_);
        // 重新组合为形状 [B, top_k, 2]
        mkpts = torch::stack({mkpts_x, mkpts_y}, -1);
        // 对 scores 也做 gather，结果 squeeze 移除多余的单例维度，形状变为 [B, top_k]
        scores = torch::gather(scores, -1, idxs).slice(-1, 0, top_k_).squeeze(1);
        
        // 插值描述符：在 M1 上根据关键点位置插值得到描述符
        auto feats = interpolator_.forward(M1, mkpts, _H1, _W1);
        feats = torch::nn::functional::normalize(feats, torch::nn::functional::NormalizeFuncOptions().dim(-1));

        // 如果插值结果 feats 的形状为 [B, 1, N, D]，则 squeeze 掉多余的第二个维度得到 [B, N, D]
        if (feats.size(1) == 1) {
            feats = feats.squeeze(1);
        }
        
        // 校正关键点比例
        auto scale = torch::tensor({rw, rh}, device_).view({1, 1, 2});
        mkpts = mkpts * scale;
        
        // 合并关键点和分数
        auto rtabmap_kptsptr = torch::cat({mkpts, scores.unsqueeze(-1)}, -1);
        
        // 过滤有效点
        auto valid_mask = scores > 0;

        // 使用 valid_mask 对 rtabmap_kptsptr 和 feats 进行索引，
        // 此时 rtabmap_kptsptr 的形状为 [B, N, 3]，feats 的形状为 [B, N, D] (D=64)
        // 索引时要求掩码的维数与被索引张量匹配，因此 valid_mask 的形状为 [B, N] 正好符合
        return {rtabmap_kptsptr.index({valid_mask}), feats.index({valid_mask})};
    }
};
TORCH_MODULE(XFeat);