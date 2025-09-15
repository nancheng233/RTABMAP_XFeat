#ifdef slots
#undef slots
#endif

#include <torch/torch.h>


class InterpolateSparse2d : public torch::nn::Module {
private:
    std::string mode_;
    bool align_corners_;

    torch::Tensor normgrid(const torch::Tensor& x, int64_t H, int64_t W) {
        // 归一化坐标到 [-1, 1]
        // 注意: C++ Tensor API需显式指定类型和设备
        auto options = torch::TensorOptions().dtype(x.dtype()).device(x.device());
        auto scale = torch::tensor({W-1, H-1}, options).toType(x.scalar_type());
        return 2.0 * (x / scale) - 1.0;
    }
public:
    InterpolateSparse2d(const std::string& mode = "bicubic", bool align_corners = false) {
        mode_ = mode;
        align_corners_ = align_corners;
    }
    
    torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& pos, int64_t H, int64_t W) {
        // C++ 的 LibTorch_unsqueeze 不支持负维度索引
        int64_t dim = pos.dim() - 2;
        auto grid = normgrid(pos, H, W).unsqueeze(dim);  // [B,N,1,2]
        
        // 调整数据类型匹配
        grid = grid.to(x.dtype());

        // 根据 mode_ 字符串转换为枚举值
        torch::nn::functional::GridSampleFuncOptions options;
        if (mode_ == "bicubic") {
            // 目前C/C++不支持
            // options.mode(torch::kBicubic);
            options.mode(torch::kBilinear);
        } else if (mode_ == "bilinear") {
            options.mode(torch::kBilinear);
        } else if (mode_ == "nearest") {
            options.mode(torch::kNearest);
        } else {
            throw std::invalid_argument("Unknown grid sample mode: " + mode_);
        }
        options.align_corners(align_corners_);
        
        // 调用 grid_sample
        auto sampled = torch::nn::functional::grid_sample(x, grid, options);
        
        // 调整维度 [B,C,N,1] -> [B,N,C]
        return sampled.permute({0, 2, 3, 1}).squeeze(-2);
    }
};
