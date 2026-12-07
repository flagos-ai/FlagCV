// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/flagcv.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

#include "cuda_image.hpp"

#ifndef FLAGCV_TEST_VENDOR
#define FLAGCV_TEST_VENDOR "nvidia"
#endif

namespace {
using flagcv_test::DeviceMemory;
using flagcv_test::Stream;
using flagcv_test::cuda_check;
using flagcv::Depth;
using flagcv::GpuMat;

void require(bool valid, const char* reason) {
  if (!valid) throw std::runtime_error(reason);
}

template<class Call>
void reject(Call call) {
  try { call(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid extended image operation accepted");
}

void upload(const cv::Mat& cpu, const DeviceMemory& gpu, const Stream& stream) {
  cuda_check(cudaMemcpyAsync(gpu.ptr, cpu.data, cpu.total() * cpu.elemSize(), cudaMemcpyHostToDevice, stream.value));
}

template<class Call>
void time_case(const char* op, const std::string& id, Call call, const Stream& stream) {
#ifdef FLAGCV_EXTRA_PERF
  using Clock = std::chrono::steady_clock;
  const auto warm = Clock::now();
  do {
    for (int i = 0; i < 32; ++i) call();
    stream.wait();
  } while (Clock::now() - warm < std::chrono::milliseconds(25));
  cudaEvent_t begin{}, end{};
  cuda_check(cudaEventCreate(&begin));
  cuda_check(cudaEventCreate(&end));
  for (int sample = 0; sample < 15; ++sample) {
    const auto start = Clock::now();
    call();
    stream.wait();
    auto wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    cuda_check(cudaEventRecord(begin, stream.value));
    for (int i = 0; i < 128; ++i) call();
    cuda_check(cudaEventRecord(end, stream.value));
    cuda_check(cudaEventSynchronize(end));
    float elapsed{};
    cuda_check(cudaEventElapsedTime(&elapsed, begin, end));
    std::cout << "SAMPLE\t" << id << '\t' << sample << '\t' << 1000 * elapsed / 128 << '\t' << wall << '\t' << op << '\n';
  }
  cudaEventDestroy(end);
  cudaEventDestroy(begin);
#else
  (void)call;
  (void)stream;
  std::cout << "PASS " << op << ' ' << id << std::endl;
#endif
}

void range_case(flagcv::Handle& handle, const Stream& stream, int w, int h, int depth) {
  cv::Mat input(h,w,CV_MAKETYPE(depth,3)), ref, actual(h,w,CV_8UC1);
  cv::RNG rng(421);
  const double high = depth == CV_8U ? 256 : 1;
  rng.fill(input, cv::RNG::UNIFORM, 0, high);
  const std::array<double,4> low{high/8, high/4, high/2, 0}, upper{high*.75, high*.80, high*.90, 0};
  cv::inRange(input, cv::Scalar(low[0],low[1],low[2]), cv::Scalar(upper[0],upper[1],upper[2]), ref);
  DeviceMemory input_gpu(input.total()*input.elemSize()), output_gpu(actual.total());
  upload(input,input_gpu,stream);
  const GpuMat src(input_gpu.ptr,w,h,depth == CV_8U ? Depth::k8U : Depth::k32F,3);
  const GpuMat dst(output_gpu.ptr,w,h,Depth::k8U,1);
  const auto call = [&] { flagcv::inRange(handle,src,low,upper,dst,stream.value); };
  call();
  cuda_check(cudaMemcpyAsync(actual.data,output_gpu.ptr,actual.total(),cudaMemcpyDeviceToHost,stream.value));
  stream.wait();
  require(flagcv_test::pixels_match(actual, ref), "inRange differs from CPU");
  reject([&] { flagcv::inRange(handle,src,low,upper,src,stream.value); });
  time_case("inRange", "inRange-"+std::to_string(w)+"x"+std::to_string(h)+"-"+std::to_string(depth), call, stream);
}

void blob_case(flagcv::Handle& handle, const Stream& stream, int w, int h, bool letterbox, int depth) {
  flagcv::Image2BlobParams params;
  params.batch = 2;
  params.width = 224;
  params.height = 224;
  params.letterbox = letterbox;
  params.value = {11, 17, 23, 0};
  params.mean = {2, 3, 4, 0};
  params.scale = {.125, .25, .5, 1};
  cv::Mat input(h*params.batch,w,CV_MAKETYPE(depth,3));
  cv::RNG rng(421);
  rng.fill(input, cv::RNG::UNIFORM, 0, depth == CV_8U ? 256 : 1);
  cv::Mat output(3*params.batch*params.height,params.width,CV_32FC1);
  DeviceMemory source(input.total()*input.elemSize()), target(output.total()*output.elemSize());
  upload(input,source,stream);
  const GpuMat src(source.ptr,w,input.rows,depth==CV_8U ? Depth::k8U : Depth::k32F,3);
  const GpuMat dst(target.ptr,output.cols,output.rows,Depth::k32F,1);
  const auto call = [&] { flagcv::blobFromImagesWithParams(handle,src,dst,params,stream.value); };
  call();
  cuda_check(cudaMemcpyAsync(output.data,target.ptr,output.total()*output.elemSize(),cudaMemcpyDeviceToHost,stream.value));
  stream.wait();
  int dw=params.width, dh=params.height;
  if (letterbox) {
    const float scale=std::min(float(dw)/w,float(dh)/h);
    dw=int(w*scale); dh=int(h*scale);
  }
  for (int n=0; n<params.batch; ++n) {
    cv::Mat resized, converted;
    cv::resize(input.rowRange(n*h,(n+1)*h),resized,{dw,dh},0,0,cv::INTER_LINEAR);
    resized.convertTo(converted,CV_32F);
    const int left=(params.width-dw)/2, top=(params.height-dh)/2;
    for (int c=0; c<3; ++c)
      for (int y=0; y<params.height; ++y)
        for (int x=0; x<params.width; ++x) {
          const auto v=x>=left && x<left+dw && y>=top && y<top+dh
              ? converted.at<cv::Vec3f>(y-top,x-left)[2-c] : float(params.value[2-c]);
          const auto expected=(v-params.mean[c])*params.scale[c];
          const auto got = output.at<float>((3*n+c)*params.height+y,x);
          if (!flagcv_test::floating_matches(got, expected, flagcv_test::float32_epsilon))
            throw std::runtime_error("blob differs from CPU at " + std::to_string(w) + "x" +
                std::to_string(h) + " depth=" + std::to_string(depth) + " letterbox=" +
                std::to_string(letterbox) + " x=" + std::to_string(x) + " y=" + std::to_string(y) +
                " expected=" + std::to_string(expected) + " got=" + std::to_string(got));
        }
  }
  time_case("blobFromImagesWithParams", "blob-"+std::to_string(w)+"x"+std::to_string(h)+"-"+
            std::to_string(letterbox)+"-"+std::to_string(depth),call,stream);
}

using Polygon = std::vector<std::pair<int,int>>;

Polygon canonical(const std::vector<cv::Point>& points) {
  Polygon result;
  for (const auto& p : points) result.emplace_back(p.x,p.y);
  std::rotate(result.begin(),std::min_element(result.begin(),result.end()),result.end());
  Polygon reversed=result;
  if (!reversed.empty()) std::reverse(reversed.begin()+1,reversed.end());
  return std::min(result,reversed);
}

std::map<Polygon,Polygon> contour_parents(const std::vector<std::vector<cv::Point>>& contours,
                                         const std::vector<cv::Vec4i>& hierarchy) {
  std::map<Polygon,Polygon> result;
  std::map<int,std::vector<int>> siblings;
  for (int i=0; i<int(contours.size()); ++i) {
    const auto record=hierarchy[i];
    for (int link: {record[0],record[1],record[2],record[3]})
      require(link == -1 || (link >= 0 && link < int(contours.size()) && link != i), "invalid contour link");
    if (record[0]>=0) require(hierarchy[record[0]][1]==i && hierarchy[record[0]][3]==record[3], "next contour link differs");
    if (record[1]>=0) require(hierarchy[record[1]][0]==i, "previous contour link differs");
    if (record[2]>=0) require(hierarchy[record[2]][3]==i && hierarchy[record[2]][1]==-1, "child contour link differs");
    const auto inserted=result.emplace(canonical(contours[i]),record[3]<0 ? Polygon{} : canonical(contours[record[3]]));
    require(inserted.second, "duplicate contour polygon");
    siblings[record[3]].push_back(i);
  }
  for (const auto& entry : siblings) {
    const auto& group=entry.second;
    int first=-1;
    for (int index : group) {
      if (hierarchy[index][1] != -1) continue;
      require(first < 0, "disconnected contour siblings");
      first=index;
    }
    require(first >= 0, "missing first sibling");
    if (entry.first >= 0) require(hierarchy[entry.first][2] == first, "incorrect first child");
    std::size_t count=0;
    for (int index=first; index>=0; index=hierarchy[index][0]) {
      require(hierarchy[index][3] == entry.first && count < group.size(), "invalid sibling chain");
      ++count;
    }
    require(count == group.size(), "incomplete sibling chain");
  }
  return result;
}

void contours_case(flagcv::Handle& handle, const Stream& stream, int w, int h, bool tree, bool empty,
                   int pattern = 0) {
  cv::Mat input(h,w,CV_8UC1,cv::Scalar(0));
  if (pattern == 1) {
    input.at<std::uint8_t>(0,0) = 255;
    input.at<std::uint8_t>(h-1,w-1) = 255;
  } else if (pattern == 2) {
    cv::line(input,{0,0},{w-1,h-1},cv::Scalar(255));
    cv::line(input,{w-2,0},{0,h-2},cv::Scalar(255));
  } else if (!empty) {
    input(cv::Rect(1,1,w/2,h/2)).setTo(255);
    input(cv::Rect(4,4,w/3,h/3)).setTo(0);
    input(cv::Rect(7,7,w/4,h/4)).setTo(255);
    input(cv::Rect(w-10,h-10,6,6)).setTo(255);
  }
  std::vector<std::vector<cv::Point>> expected;
  std::vector<cv::Vec4i> expected_h;
  cv::findContours(input,expected,expected_h,tree ? cv::RETR_TREE : cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
  const auto capacity=4*w*h;
  const auto bytes=flagcv::contourWorkspaceSize(w,h);
  DeviceMemory source(input.total()), points(capacity*8ULL), offsets((capacity+1)*4ULL),
               hierarchy(capacity*16ULL), counts(16), workspace(bytes);
  upload(input,source,stream);
  const GpuMat src(source.ptr,w,h,Depth::k8U,1);
  const flagcv::Contours dst{{points.ptr,2,capacity,Depth::k32S,1}, {offsets.ptr,capacity+1,1,Depth::k32S,1},
                             {hierarchy.ptr,4,capacity,Depth::k32S,1}, {counts.ptr,4,1,Depth::k32S,1}};
  const auto mode=tree ? flagcv::ContourMode::kTree : flagcv::ContourMode::kExternal;
  const auto call=[&] { flagcv::findContours(handle,src,dst,{workspace.ptr,bytes},mode,stream.value); };
  call();
  int found[4]{};
  cuda_check(cudaMemcpyAsync(found,counts.ptr,sizeof(found),cudaMemcpyDeviceToHost,stream.value));
  stream.wait();
  require(found[0]==int(expected.size()) && found[1]>=0 && found[1]<=capacity, "invalid contour counts");
  if (found[0]) {
    std::vector<cv::Point> vertices(found[1]);
    std::vector<int> split(found[0]+1);
    std::vector<cv::Vec4i> links(found[0]);
    cuda_check(cudaMemcpyAsync(vertices.data(),points.ptr,vertices.size()*sizeof(cv::Point),cudaMemcpyDeviceToHost,stream.value));
    cuda_check(cudaMemcpyAsync(split.data(),offsets.ptr,split.size()*sizeof(int),cudaMemcpyDeviceToHost,stream.value));
    cuda_check(cudaMemcpyAsync(links.data(),hierarchy.ptr,links.size()*sizeof(cv::Vec4i),cudaMemcpyDeviceToHost,stream.value));
    stream.wait();
    require(split.front()==0 && split.back()==found[1] && std::is_sorted(split.begin(),split.end()), "invalid contour offsets");
    std::vector<std::vector<cv::Point>> actual;
    for (int i=0; i<found[0]; ++i) actual.emplace_back(vertices.begin()+split[i],vertices.begin()+split[i+1]);
    require(contour_parents(actual,links)==contour_parents(expected,expected_h), "contour polygons or hierarchy differ");
  }
  reject([&] { flagcv::findContours(handle,src,dst,{workspace.ptr,bytes-1},mode,stream.value); });
  reject([&] { flagcv::findContours(handle,src,dst,{source.ptr,bytes},mode,stream.value); });
  time_case("findContours", "contours-"+std::to_string(w)+"x"+std::to_string(h)+"-"+
            std::to_string(tree)+"-"+std::to_string(empty),call,stream);
}
}  // namespace

int main(int argc, char** argv) {
  cv::setNumThreads(1);
  flagcv::Handle handle(FLAGCV_TEST_VENDOR,0);
  const Stream stream;
  const std::string selection=argc > 1 ? argv[1] : "all";
  int failures=0;
  const auto run = [&](auto invoke) {
    try { invoke(); } catch (const std::exception& e) { ++failures; std::cerr << e.what() << '\n'; }
  };
  try {
    for (int depth: {CV_8U,CV_32F}) {
      for (const auto& size : {cv::Size(224,224),cv::Size(640,480),cv::Size(1920,1080)}) {
        if (selection=="all" || selection=="range")
          run([&] { range_case(handle,stream,size.width,size.height,depth); });
        if (selection=="all" || selection=="blob") {
          run([&] { blob_case(handle,stream,size.width,size.height, false,depth); });
          run([&] { blob_case(handle,stream,size.width,size.height, true,depth); });
        }
      }
    }
#ifndef FLAGCV_EXTRA_PERF
    if (selection=="all" || selection=="blob")
      run([&] { blob_case(handle,stream,37,19,true,CV_8U); });
#endif
    if (selection=="all" || selection=="contour") {
      for (const auto& size : {cv::Size(32,32),cv::Size(224,224),cv::Size(640,480),cv::Size(1920,1080)})
        for (bool tree : {false,true}) run([&] { contours_case(handle,stream,size.width,size.height,tree,false); });
#ifndef FLAGCV_EXTRA_PERF
      run([&] { contours_case(handle,stream,32,32,true,true); });
      run([&] { contours_case(handle,stream,19,13,true,false,1); });
      run([&] { contours_case(handle,stream,41,32,true,false,2); });
#endif
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return failures != 0;
}
