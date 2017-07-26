# absval_layer.cpp

` 20: Dtype* top_data = top[0]->mutable_cpu_data(); -> 20: Ftype* top_data = top[0]->mutable_cpu_data<Ftype>();`

# accuracy_layer.cpp
    
```
58: caffe_set(nums_buffer_.count(), Dtype(0), nums_buffer_.mutable_cpu_data());
      caffe_set(top[1]->count(), Dtype(0), top[1]->mutable_cpu_data()); 
->

53： nums_buffer_.set_data(0.F);
       top[1]->set_data(0.F);
```


```
110: // convert diff to Btype
  bottom[0]->mutable_cpu_diff<Btype>();
  bottom[0]->set_diff(0.F);
```
# base_conv_layer.cpp

```
  167: this->blobs_[0].reset(new Blob<Dtype>(weight_shape)); ->
  153: this->blobs_[0] = Blob::create<Ftype, Btype>(weight_shape);
```

# base_data_layer.cpp

`28: data_transformer_.reset(
      new DataTransformer<Dtype>(transform_param_, this->phase_));` ->

`54: data_transformers_[i] = make_shared<DataTransformer<Ftype>>(transform_param_, this->phase_);`

# batch_norm_layer.cpp

`21: eps_ = param.eps(); -> 23: eps_ = std::max<float>(param.eps(), 0.0001f);`

```
26: vector<int> sz;
    sz.push_back(channels_);
    this->blobs_[0].reset(new Blob<Dtype>(sz)); 
    sz[0] = 1;
    this->blobs_[2].reset(new Blob<Dtype>(sz));  ->

38: this->blobs_[0] = Blob::create<Ftype>(channels_);  // mean
    this->blobs_[0]->set_data(0.)
    this->blobs_[2] = Blob::create<Ftype>(1);  // variance correction
    this->blobs_[2]->set_data(0.);
```

```
94：if (bottom[0] != top[0]) {
    caffe_copy(bottom[0]->count(), bottom_data, top_data);
  } ->

155: if (bottom[0] != top[0]) {
     caffe_copy(top_size, bottom_data, top_data);
```

```
caffe_powx(top[0]->count(), top_data, Dtype(2),
        temp_.mutable_cpu_data());  // (X-EX)^2

See more details about caffe_ operation
```
# batch_reindex.cpp

```
63: caffe_set(bottom[0]->count(), Dtype(0), bot_diff); ->
51: caffe_set(bottom[0]->count(), Btype(0), bot_diff);

```

# bias_layer.cpp
_how to use 'template' properly_

```
74: const Dtype* bias_data = ((bottom.size() > 1) ? bottom[1] : this->blobs_[0].get())->cpu_data(); ->
74: const Ftype* bias_data = ((bottom.size() > 1) ? bottom[1] : this->blobs_[0].get())->template cpu_data<Ftype>();
```

```
102: Dtype* bias_diff = (bias_param ? this->blobs_[0].get() : bottom[1])
        ->mutable_cpu_diff(); ->
102: Btype* bias_diff = (bias_param ? this->blobs_[0].get() :
        bottom[1])->template mutable_cpu_diff<Btype>();
```

```
106: caffe_cpu_gemv(CblasNoTrans, bias_dim_, inner_dim_, Dtype(1),
          top_diff, bias_multiplier_.cpu_data(), Dtype(accum), bias_diff); ->
106: caffe_cpu_gemv(CblasNoTrans, bias_dim_, inner_dim_, Btype(1),
          top_diff, bias_multiplier_.template cpu_data<Btype>(), Btype(accum), bias_diff);
```