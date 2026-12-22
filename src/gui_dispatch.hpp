#pragma once
#include <opencv2/highgui.hpp>
#include <atomic>
#include <map>
#include <mutex>
#include <vector>
#include <string>

// 图像在发布时复制，GUI 主线程只消费最新的一组窗口内容。
class GuiDispatch {
public:
    explicit GuiDispatch(bool enabled): enabled_(enabled) {}
    bool enabled() const { return enabled_; }
    void namedWindow(const std::string& name, int flags) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_); windows_.emplace_back(name, flags);
    }
    void resizeWindow(const std::string& name, int w, int h) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_); sizes_[name]={w,h};
    }
    void imshow(const std::string& name, const cv::Mat& image) {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        image.copyTo(images_[name]);
    }
    int waitKey(int) { return key_.exchange(-1); }
    double getWindowProperty(const std::string&, int) { return closed_ ? 0 : 1; }
    void pump(int delay) {
        if (!enabled_) return;
        std::map<std::string,cv::Mat> images;
        {
            std::lock_guard lock(mutex_);
            for (const auto& [name,flags]:windows_) { cv::namedWindow(name,flags); opened_.push_back(name); }
            windows_.clear();
            for (const auto& [name,size]:sizes_) cv::resizeWindow(name,size.width,size.height);
            sizes_.clear(); images.swap(images_);
        }
        for (const auto& [name,image]:images) cv::imshow(name,image);
        const auto key=cv::waitKey(delay);
        if (key>=0) key_=key;
        for (const auto& name:opened_) if (cv::getWindowProperty(name,cv::WND_PROP_VISIBLE)==0) closed_=true;
    }
private:
    bool enabled_;
    std::mutex mutex_;
    std::vector<std::pair<std::string,int>> windows_;
    std::vector<std::string> opened_;
    std::map<std::string,cv::Size> sizes_;
    std::map<std::string,cv::Mat> images_;
    std::atomic<int> key_{-1};
    std::atomic<bool> closed_{false};
};
