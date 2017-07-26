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

# concat_layer.cpp
_NOT to use 'template' ?_

```
64：const Dtype* bottom_data = bottom[i]->cpu_data(); ->
64: const Ftype* bottom_data = bottom[i]->cpu_data<Ftype>();
```

# contrastive_loss_layer.cpp
_use 'Ftype' in LayerSetup?_

```
void ContrastiveLossLayer<Ftype, Btype>::LayerSetUp(
27: summer_vec_.mutable_cpu_data()[i] = Dtype(1); ->

27: summer_vec_.mutable_cpu_data()[i] = Ftype(1);
```
_do not use 'template' & how to add Ftype in 'caffe_sub'_

```
35: caffe_sub(
      count,
      bottom[0]->cpu_data(),  // a
      bottom[1]->cpu_data(),  // b
      diff_.mutable_cpu_data());  // a_i-b_i ->
35: caffe_sub<Ftype>(
      count,
      bottom[0]->cpu_data<Ftype>(),  // a
      bottom[1]->cpu_data<Ftype>(),  // b
      diff_.mutable_cpu_data());  // a_i-b_i
```

_delete 'static_cast?'_
```
60: loss = loss / static_cast<Dtype>(bottom[0]->num()) / Dtype(2); ->
59: loss = loss / bottom[0]->num() / 2.F;
```

_how to set 'caffe_cpu_axpby' correctly_
```
80: caffe_cpu_axpby(
              channels,
              alpha,
              diff_.cpu_data() + (j*channels),
              Dtype(0.0),
              bout + (j*channels)); ->
79: caffe_cpu_axpby(
              channels,
              Btype(alpha),
              diff_.template cpu_data<Btype>() + (j*channels),
              Btype(0.0),
              bout + (j*channels));

```

# crop_layer.cpp

_use 'Dtype'_
```
71: template <typename Ftype, typename Btype>
template <typename Dtype>
void CropLayer<Ftype, Btype>::crop_copy(const vector<Blob*>& bottom,
             const vector<Blob*>& top,
             const vector<int>& offsets,
             vector<int> indices,
             int cur_dim,
             const Dtype* src_data,
             Dtype* dest_data,
             bool is_forward) {
```

# eltwise_layer.cpp
_'Null' change_
```
48: const Dtype* bottom_data_a = NULL;
48: const Ftype* bottom_data_a = nullptr;
```

# embed_layer.cpp
_'bias term' -> 'template' usage_

```
57: if (bias_term_) {
    vector<int> bias_shape(1, M_);
    bias_multiplier_.Reshape(bias_shape);
    caffe_set(M_, Dtype(1), bias_multiplier_.mutable_cpu_data());
  } ->

57: if (bias_term_) {
    vector<int> bias_shape(1, M_);
    bias_multiplier_.Reshape(bias_shape);
    caffe_set<Ftype>(M_, Ftype(1), bias_multiplier_.template mutable_cpu_data<Ftype>());
  }
```

_'template' for 'weight' term?_
```
68: const Dtype* weight = this->blobs_[0]->cpu_data(); ->
68: const Ftype* weight = this->blobs_[0]->template cpu_data<Ftype>();
```
_the same way for adjusting 'weight_diff' & 'bias_diff': gradient w.r.t. weight/ bias_

# euclidean_loss_layer.cpp
_'diff_template'?_
```
21: caffe_sub(
      count,
      bottom[0]->cpu_data(),
      bottom[1]->cpu_data(),
      diff_.mutable_cpu_data()); ->

21: caffe_sub<Ftype>(
      count,
      bottom[0]->cpu_data<Ftype>(),
      bottom[1]->cpu_data<Ftype>(),
      diff_.template mutable_cpu_data());
```

```
38: caffe_cpu_axpby(
          bottom[i]->count(),              // count
          alpha,                              // alpha
          diff_.cpu_data(),                   // a
          Dtype(0),                           // beta
          bottom[i]->mutable_cpu_diff());  // b
38: caffe_cpu_axpby<Btype>(
          bottom[i]->count(),              // count
          alpha,                              // alpha
          diff_.template cpu_data<Btype>(),       // a
          Btype(0),                           // beta
          bottom[i]->mutable_cpu_diff<Btype>());  // b
```
# filter_layer.cpp

_Ftype exists in reshape func_
```
30: const Dtype* bottom_data_selector = bottom[selector_index]->cpu_data(); ->
30: const Ftype* bottom_data_selector = bottom[selector_index]->cpu_data<Ftype>();
```

# multinomial_logistic_loss_layer.cpp
_???????????_
```
30: Dtype prob = std::max(
        bottom_data[i * dim + label], Dtype(kLOG_THRESHOLD)); ->
30: bottom_data[i * dim + label],
        tol<Ftype>(kLOG_THRESHOLD, min_dtype<Ftype>()));
```

# sigmoid_cross_entropy_loss_layer.cpp
_HINT_

**REMOVE ALL normalization or normalizer related functions**