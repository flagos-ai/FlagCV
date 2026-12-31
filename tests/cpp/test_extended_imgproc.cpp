// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include <flagcv/flagcv.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include "common/cuda_image.hpp"

#ifndef FLAGCV_TEST_VENDOR
#define FLAGCV_TEST_VENDOR "nvidia"
#endif

namespace {
using flagcv_test::DeviceMemory;
using flagcv_test::Image;
using flagcv_test::bytes_equal;
using flagcv_test::depth_for;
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
  cuda_check(cudaMemcpyAsync(gpu.ptr, cpu.data, cpu.total() * cpu.elemSize(),
                             cudaMemcpyHostToDevice, stream.value));
}

template<class Call>
void time_case(const char* op, const std::string& id, Call call, const Stream& stream,
               bool performance) {
  if (!performance) {
    std::cout << "PASS " << op << ' ' << id << std::endl;
    return;
  }
  using Clock = std::chrono::steady_clock;
  const auto warm = Clock::now();
  do {
    for (int i = 0; i < 32; ++i) call();
    stream.wait();
  } while (Clock::now() - warm < std::chrono::milliseconds(25));
  struct Events {
    cudaEvent_t begin{}, end{};
    ~Events() {
      if (begin) (void)cudaEventDestroy(begin);
      if (end) (void)cudaEventDestroy(end);
    }
  } events;
  cuda_check(cudaEventCreate(&events.begin));
  cuda_check(cudaEventCreate(&events.end));
  for (int sample = 0; sample < 15; ++sample) {
    const auto start = Clock::now();
    call();
    stream.wait();
    const auto api = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    cuda_check(cudaEventRecord(events.begin, stream.value));
    constexpr int calls = 128;
    for (int i = 0; i < calls; ++i) call();
    cuda_check(cudaEventRecord(events.end, stream.value));
    cuda_check(cudaEventSynchronize(events.end));
    float elapsed{};
    cuda_check(cudaEventElapsedTime(&elapsed, events.begin, events.end));
    std::cout << op << ',' << id << ',' << sample << ',' << 1000 * elapsed / calls << ',' << api << '\n';
  }
}

void range_case(flagcv::Handle& handle, const Stream& stream, int w, int h, int depth, bool performance = false) {
  cv::Mat input(h,w,CV_MAKETYPE(depth,3)), ref, actual(h,w,CV_8UC1);
  cv::RNG rng(421);
  const double high = depth == CV_8U ? 256 : 1;
  rng.fill(input, cv::RNG::UNIFORM, 0, high);
  const std::array<double,4> low{high/8, high/4, high/2, 0}, upper{high*.75, high*.80, high*.90, 0};
  cv::inRange(input, cv::Scalar(low[0],low[1],low[2]), cv::Scalar(upper[0],upper[1],upper[2]), ref);
  DeviceMemory input_gpu(input.total()*input.elemSize()), output_gpu(actual.total());
  upload(input,input_gpu,stream);
  const GpuMat src(input_gpu.ptr,w,h,depth_for(depth),3);
  const GpuMat dst(output_gpu.ptr,w,h,Depth::k8U,1);
  const auto call = [&] { flagcv::inRange(handle,src,low,upper,dst,stream.value); };
  call();
  cuda_check(cudaMemcpyAsync(actual.data,output_gpu.ptr,actual.total(),cudaMemcpyDeviceToHost,stream.value));
  stream.wait();
  require(flagcv_test::pixels_match(actual, ref), "inRange differs from CPU");
  if (!performance && w == 224 && depth == CV_8U) {
    cv::Mat convenience(h, w, CV_8UC1);
    cv::Mat initial(h, w, CV_8UC1, cv::Scalar(19));
    upload(initial, output_gpu, stream);
    flagcv::inRange(src, low, upper, dst, stream.value);
    cuda_check(cudaMemcpyAsync(convenience.data, output_gpu.ptr, convenience.total(),
                               cudaMemcpyDeviceToHost, stream.value));
    stream.wait();
    require(flagcv_test::bytes_equal(actual, convenience), "inRange convenience output differs");
  }
  reject([&] { flagcv::inRange(handle,src,low,upper,src,stream.value); });
  time_case("inRange", "inRange-"+std::to_string(w)+"x"+std::to_string(h)+"-"+std::to_string(depth), call, stream, performance);
}

void range_boundaries(flagcv::Handle& handle, const Stream& stream, int depth, int channels) {
  Image src(5, 11, CV_MAKETYPE(depth, channels), 2, 1, 7);
  Image dst(5, 11, CV_8UC1, 1, 2, 5);
  src.host.setTo(cv::Scalar::all(19));
  dst.host.setTo(cv::Scalar::all(91));
  double minimum = -8, maximum = 8;
  switch (depth) {
    case CV_8U: minimum = 0; maximum = 255; break;
    case CV_8S: minimum = -128; maximum = 127; break;
    case CV_16U: minimum = 0; maximum = 65535; break;
    case CV_16S: minimum = -32768; maximum = 32767; break;
    case CV_32S:
      minimum = std::numeric_limits<int>::min();
      maximum = std::numeric_limits<int>::max();
      break;
  }
  const int inset = channels == 1 ? 1 : 0;
  const flagcv::BorderValue low{minimum + inset, minimum + 1, minimum + 2, minimum + 3};
  const flagcv::BorderValue high{maximum - inset, maximum - 1, maximum - 2, maximum - 3};
  auto pixels = src.pixels();
  pixels.setTo(cv::Scalar::all(5));
  for (int c = 0; c < channels; ++c) {
    cv::Mat values(pixels.size(), CV_64FC1, cv::Scalar(5));
    auto* row = values.ptr<double>(0);
    row[0] = low[c];
    row[1] = high[c];
    row[2 + c] = c == 0 ? minimum : low[c] - 1;
    row[6 + c] = c == 0 ? maximum : high[c] + 1;
    if (depth == CV_32F || depth == CV_64F)
      values.ptr<double>(1)[c] = std::numeric_limits<double>::quiet_NaN();
    if (depth == CV_64F) {
      values.ptr<double>(2)[0] = std::nextafter(low[c], -std::numeric_limits<double>::infinity());
      values.ptr<double>(2)[1] = std::nextafter(high[c], std::numeric_limits<double>::infinity());
    }
    cv::Mat converted;
    values.convertTo(converted, depth);
    cv::insertChannel(converted, pixels, c);
  }
  cv::Mat expected;
  cv::inRange(pixels, cv::Scalar(low[0], low[1], low[2], low[3]),
              cv::Scalar(high[0], high[1], high[2], high[3]), expected);
  src.upload(stream.value);
  dst.upload(stream.value);
  flagcv::inRange(handle, src.view(), low, high, dst.view(), stream.value);
  auto actual = dst.download(stream);
  require(bytes_equal(actual(dst.roi), expected), "pitched inRange mask differs from CPU");
  dst.pixels().copyTo(actual(dst.roi));
  require(bytes_equal(actual, dst.host), "inRange wrote outside the destination view");
  require(bytes_equal(src.host, src.download(stream)), "inRange changed its source");
}

void blob_case(flagcv::Handle& handle, const Stream& stream, int w, int h, bool letterbox, int depth,
               int batch = 2, bool swap = true, int target_w = 224, int target_h = 224,
               bool performance = false) {
  flagcv::Image2BlobParams params;
  params.batch = batch;
  params.width = target_w;
  params.height = target_h;
  params.swap_rb = swap;
  params.letterbox = letterbox;
  params.value = {11, 17, 23, 0};
  params.mean = {2, 3, 4, 0};
  params.scale = {.125, .25, .5, 1};
  cv::Mat input(h*params.batch,w,CV_MAKETYPE(depth,3));
  cv::RNG rng(421);
  const double lo = depth == CV_16S ? -2800 : depth == CV_64F ? -9 : 0;
  const double hi = depth == CV_8U ? 256 : depth == CV_16U ? 64000 : depth == CV_16S ? 3200 :
                    depth == CV_64F ? 9 : 1;
  rng.fill(input, cv::RNG::UNIFORM, lo, hi);
  cv::Mat output(3*params.batch*params.height,params.width,CV_32FC1);
  DeviceMemory source(input.total()*input.elemSize()), target(output.total()*output.elemSize());
  upload(input,source,stream);
  const GpuMat src(source.ptr,w,input.rows,depth_for(depth),3);
  const GpuMat dst(target.ptr,output.cols,output.rows,Depth::k32F,1);
  const auto call = [&] { flagcv::blobFromImagesWithParams(handle,src,dst,params,stream.value); };
  call();
  cuda_check(cudaMemcpyAsync(output.data,target.ptr,output.total()*output.elemSize(),cudaMemcpyDeviceToHost,stream.value));
  stream.wait();
  if (!performance && w == 37 && depth == CV_8U && letterbox) {
    cv::Mat convenience(output.size(), output.type(), cv::Scalar(19));
    upload(convenience, target, stream);
    flagcv::blobFromImagesWithParams(src, dst, params, stream.value);
    cuda_check(cudaMemcpyAsync(convenience.data, target.ptr,
                               convenience.total() * convenience.elemSize(),
                               cudaMemcpyDeviceToHost, stream.value));
    stream.wait();
    require(flagcv_test::bytes_equal(output, convenience), "blob convenience output differs");
  }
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
    for (int c=0; c<3; ++c) {
      const int source_channel = swap ? 2-c : c;
      for (int y=0; y<params.height; ++y)
        for (int x=0; x<params.width; ++x) {
          const auto v=x>=left && x<left+dw && y>=top && y<top+dh
              ? converted.at<cv::Vec3f>(y-top,x-left)[source_channel] : float(params.value[source_channel]);
          const auto expected=(v-params.mean[c])*params.scale[c];
          const auto got = output.at<float>((3*n+c)*params.height+y,x);
          if (!flagcv_test::floating_matches(got, expected, flagcv_test::float32_epsilon))
            throw std::runtime_error("blob differs from CPU at " + std::to_string(w) + "x" +
                std::to_string(h) + " depth=" + std::to_string(depth) + " letterbox=" +
                std::to_string(letterbox) + " x=" + std::to_string(x) + " y=" + std::to_string(y) +
                " expected=" + std::to_string(expected) + " got=" + std::to_string(got));
        }
    }
  }
  time_case("blobFromImagesWithParams", "blob-"+std::to_string(w)+"x"+std::to_string(h)+"-"+
            std::to_string(letterbox)+"-"+std::to_string(depth),call,stream,performance);
}

using Polygon = std::vector<std::pair<int,int>>;

Polygon canonical(const std::vector<cv::Point>& points) {
  Polygon result;
  Polygon input;
  for (const auto& p : points) input.emplace_back(p.x, p.y);
  const auto smallest = *std::min_element(input.begin(), input.end());
  for (std::size_t i = 0; i < input.size(); ++i) {
    if (input[i] != smallest) continue;
    Polygon rotated = input;
    std::rotate(rotated.begin(), rotated.begin()+i, rotated.end());
    if (result.empty() || rotated < result) result = rotated;
    std::reverse(rotated.begin()+1, rotated.end());
    if (rotated < result) result = std::move(rotated);
  }
  return result;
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
                   int pattern = 0, bool performance = false) {
  cv::Mat input(h,w,CV_8UC1,cv::Scalar(0));
  if (pattern == 1) {
    input.at<std::uint8_t>(0,0) = 255;
    input.at<std::uint8_t>(h-1,w-1) = 255;
  } else if (pattern == 2) {
    cv::line(input,{0,0},{w-1,h-1},cv::Scalar(255));
    cv::line(input,{w-2,0},{0,h-2},cv::Scalar(255));
  } else if (pattern == 3) {
    cv::RNG rng(421);
    rng.fill(input, cv::RNG::UNIFORM, 0, 256);
    cv::threshold(input, input, 190, 255, cv::THRESH_BINARY);
  } else if (pattern == 4) {
    for (int y = 0; y < h; y += 2)
      for (int x = 0; x < w; x += 2) input.at<std::uint8_t>(y,x) = 255;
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
  const bool compare_convenience = w == 32 && tree && !empty;
  std::vector<std::vector<cv::Point>> explicit_contours;
  std::vector<cv::Vec4i> explicit_links;
  for (int repeat = 0; repeat < 2; ++repeat) {
    const bool convenience = repeat == 1 && compare_convenience;
    if (convenience)
      flagcv::findContours(src, dst, {workspace.ptr, bytes}, mode, stream.value);
    else
      call();
    int found[4]{};
    cuda_check(cudaMemcpyAsync(found,counts.ptr,sizeof(found),cudaMemcpyDeviceToHost,stream.value));
    stream.wait();
    require(found[2] == 0 && found[3] == 0, "contour tracing reported failure");
    require(found[0]==int(expected.size()) && found[1]>=0 && found[1]<=capacity, "invalid contour counts");
    std::vector<int> split(found[0]+1);
    cuda_check(cudaMemcpyAsync(split.data(),offsets.ptr,split.size()*sizeof(int),cudaMemcpyDeviceToHost,stream.value));
    stream.wait();
    require(split.front()==0 && split.back()==found[1] &&
            std::adjacent_find(split.begin(), split.end(), std::greater_equal<int>()) == split.end(),
            "invalid contour offsets");
    if (!found[0]) continue;
    std::vector<cv::Point> vertices(found[1]);
    std::vector<cv::Vec4i> links(found[0]);
    cuda_check(cudaMemcpyAsync(vertices.data(),points.ptr,vertices.size()*sizeof(cv::Point),cudaMemcpyDeviceToHost,stream.value));
    cuda_check(cudaMemcpyAsync(links.data(),hierarchy.ptr,links.size()*sizeof(cv::Vec4i),cudaMemcpyDeviceToHost,stream.value));
    stream.wait();
    std::vector<std::vector<cv::Point>> actual;
    for (int i=0; i<found[0]; ++i) actual.emplace_back(vertices.begin()+split[i],vertices.begin()+split[i+1]);
    require(contour_parents(actual,links)==contour_parents(expected,expected_h), "contour polygons or hierarchy differ");
    if (repeat == 0 && compare_convenience) {
      explicit_contours = actual;
      explicit_links = links;
    } else if (convenience) {
      require(actual == explicit_contours && links == explicit_links,
              "findContours convenience output differs");
    }
  }
  reject([&] { flagcv::findContours(handle,src,dst,{workspace.ptr,bytes-1},mode,stream.value); });
  reject([&] { flagcv::findContours(handle,src,dst,{source.ptr,bytes},mode,stream.value); });
  time_case("findContours", "contours-"+std::to_string(w)+"x"+std::to_string(h)+"-"+
            std::to_string(tree)+"-"+std::to_string(empty),call,stream,performance);
}
}  // namespace

int main(int argc, char** argv) {
  cv::setNumThreads(1);
  flagcv::Handle handle(FLAGCV_TEST_VENDOR,0);
  flagcv::setDevice(handle.backend());
  const Stream stream;
  const std::string selection=argc > 1 ? argv[1] : "all";
  int failures=0;
  const auto run = [&](auto invoke) {
    try { invoke(); } catch (const std::exception& e) { ++failures; std::cerr << e.what() << '\n'; }
  };
  try {
    if (selection == "--performance") {
      std::cout << "op,case_id,sample,event_us,api_us\n";
      range_case(handle,stream,640,480,CV_8U,true);
      blob_case(handle,stream,640,480,true,CV_8U,2,true,224,224,true);
      contours_case(handle,stream,224,224,true,false,0,true);
      return 0;
    }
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
    if (selection=="all" || selection=="range") {
      for (int depth : {CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F})
        for (int channels : {1, 2, 3, 4})
          run([&] { range_boundaries(handle, stream, depth, channels); });
    }
    if (selection=="all" || selection=="blob") {
      run([&] { blob_case(handle,stream,37,19,true,CV_8U); });
      for (int depth : {CV_16U, CV_16S, CV_64F}) {
        run([&] { blob_case(handle,stream,37,19,false,depth,1,false,29,23); });
        run([&] { blob_case(handle,stream,19,37,true,depth,3,true,23,29); });
      }
    }
    if (selection=="all" || selection=="contour") {
      for (const auto& size : {cv::Size(32,32),cv::Size(224,224),cv::Size(640,480),cv::Size(1920,1080)})
        for (bool tree : {false,true}) run([&] { contours_case(handle,stream,size.width,size.height,tree,false); });
      for (bool tree : {false, true}) {
        run([&] { contours_case(handle,stream,32,32,tree,true); });
        run([&] { contours_case(handle,stream,63,49,tree,false,3); });
        run([&] { contours_case(handle,stream,65,33,tree,false,4); });
      }
      run([&] { contours_case(handle,stream,19,13,true,false,1); });
      run([&] { contours_case(handle,stream,41,32,true,false,2); });
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return failures != 0;
}
