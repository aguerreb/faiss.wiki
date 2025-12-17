# Faiss + Scalable Vector Search Usage

This guide shows how to instantiate, configure, and query SVS indices and how to enable LVQ/LeanVec compression through the Faiss API surface.
See [Building with Intel SVS](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md#building-with-intelr-svs) for details on how to enable SVS.

SVS indices behave as any other Faiss index.

In Python

```python
graph_max_degree = 32
index = faiss.IndexSVSVamana(d, graph_max_degree) # build the index (DynamicVamana, float32)

print(index.is_trained)
index.add(xb)                  # add vectors to the index
print(index.ntotal)

k = 4                          # we want to see 4 nearest neighbors
D, I = index.search(xq, k)  
```

SVS indices are available through the index factory as well:
```python
# example of using factory for SVS Vamana uncompressed
index = faiss.index_factory(d, 'SVSVamana32', faiss.METRIC_L2)           
index.add(xb)
index.search(xq, k)
```

In C++

```
Complete
```

## Enabling vector compression: LVQ and LeanVec

The following examples show how to use the Vamana index with LVQ and LeanVec vector compression. **These are enabled on Intel hardware only**.

```python
# LVQ
lvq_idx = faiss.IndexSVSVamanaLVQ(d, graph_max_degree, faiss.METRIC_L2, faiss.SVS_LVQ4x8)  
lvq_idx.add(xb)
lvq_idx.search(xq, k)
```


```python
# LeanVec
leanvec_dim = 256  # Target dimensionality, set to 0 for default d//2
leanvec_idx = faiss.IndexSVSVamanaLeanVec(d, graph_max_degree, faiss.METRIC_L2, leanvec_dim, faiss.SVS_LeanVec4x8)
leanvec_idx.train(xb)
leanvec_idx.add(xb)
leanvec_idx.search(xq, k)

```

Note that the **index needs to be trained** when using LeanVec compression.


Same examples using the index factory:

```python
# example of using index factory for SVS Vamana with LVQ compression
lvq_idx = faiss.index_factory(d, 'SVSVamana32,LVQ4x4', faiss.METRIC_L2)           

# example of using index factory for SVS Vamana LeanVec, default leanvec_dim = d//2
leanvec_idx = faiss.index_factory(d, 'SVSVamana32,LeanVec4x8', faiss.METRIC_L2)     

# example of using index factory for SVS Vamana LeanVec with leanvec_dim = 256
leanvec_idx2 = faiss.index_factory(d, 'SVSVamana32,LeanVec4x8_256', faiss.METRIC_L2) 
```

In C++

```
Complete
```


See [Faiss + SVS Overview](SVS-integration.md) for the LVQ and LeanVec available configurations.
