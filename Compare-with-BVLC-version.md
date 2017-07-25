* absval_layer.cpp

` 20: Dtype* top_data = top[0]->mutable_cpu_data();` -> `20: Ftype* top_data = top[0]->mutable_cpu_data<Ftype>();`
* accuracy_layer.cpp
    
` 58: caffe_set(nums_buffer_.count(), Dtype(0), nums_buffer_.mutable_cpu_data());`
    
`    caffe_set(top[1]->count(), Dtype(0), top[1]->mutable_cpu_data());`
 
->

` 53： nums_buffer_.set_data(0.F);`

`    top[1]->set_data(0.F);`

`110: // convert diff to Btype`

` bottom[0]->mutable_cpu_diff<Btype>();`
 
` bottom[0]->set_diff(0.F);`

* base_conv_layer.cpp

`167: this->blobs_[0].reset(new Blob<Dtype>(weight_shape));` ->

`153: this->blobs_[0] = Blob::create<Ftype, Btype>(weight_shape);`
