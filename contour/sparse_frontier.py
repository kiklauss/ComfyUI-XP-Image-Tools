"""Exact Dijkstra with nine fixed bytes/node and a bounded lazy frontier.

The distance (float64) and predecessor (int8) remain at original resolution.
Only frontier entries use a heap, rather than allocating heap/positions for
every grid node. Tie order, edge arithmetic and neighbour order match 05.
"""
import numpy as np
from numba import njit


@njit(cache=True,nogil=True)
def _before(key,node,other_key,other_node):
    return key<other_key or (key==other_key and node<other_node)


@njit(cache=True,nogil=True)
def _push(nodes,keys,size,node,key):
    index=size
    while index:
        parent=(index-1)//2
        if not _before(key,node,keys[parent],nodes[parent]):break
        nodes[index],keys[index]=nodes[parent],keys[parent]
        index=parent
    nodes[index],keys[index]=node,key
    return size+1


@njit(cache=True,nogil=True)
def _pop(nodes,keys,size):
    node,key=nodes[0],keys[0];size-=1
    if size:
        last,last_key=nodes[size],keys[size];index=0
        while index*2+1<size:
            child=index*2+1
            if child+1<size and _before(keys[child+1],nodes[child+1],keys[child],nodes[child]):child+=1
            if not _before(keys[child],nodes[child],last_key,last):break
            nodes[index],keys[index]=nodes[child],keys[child];index=child
        nodes[index],keys[index]=last,last_key
    return node,key,size


@njit(cache=True,nogil=True)
def grid_path(cost,anchor=-1,max_frontier=8_000_000,cutoff=np.inf):
    h,w=cost.shape;stride=w-1;count=(h+1)*stride
    distance=np.full(count,np.inf,np.float64)
    predecessor=np.zeros(count,np.int8)
    capacity=min(max_frontier,max(w+1,65536))
    nodes=np.empty(capacity,np.int32);keys=np.empty(capacity,np.float64)
    margin=min(16,max(1,w//10))
    low,high=(margin-1,w-margin) if anchor<0 else (anchor-1,anchor)
    if high-low>capacity:raise MemoryError('Frontier workspace budget exceeded')
    size=0
    for col in range(low,high):
        distance[col]=0.;size=_push(nodes,keys,size,col,0.)
    visited=0;peak=size;end=-1
    while size:
        node,key,size=_pop(nodes,keys,size)
        if key!=distance[node]:continue
        if key>=cutoff:return np.empty((0,2),np.int32),np.inf,visited,peak
        visited+=1;y,c=node//stride,node%stride;x=c+1
        if y==h and low<=c<high:end=node;break
        for direction in range(4):
            if direction==0:
                if y==0:continue
                other=node-stride;weight=np.float32((cost[y-1,x-1]+cost[y-1,x])*np.float32(.5));back=2
            elif direction==1:
                if c==0 or y==0 or y==h:continue
                other=node-1;weight=np.float32((cost[y-1,x-1]+cost[y,x-1])*np.float32(.5));back=4
            elif direction==2:
                if c==stride-1 or y==0 or y==h:continue
                other=node+1;weight=np.float32((cost[y-1,x]+cost[y,x])*np.float32(.5));back=3
            else:
                if y==h:continue
                other=node+stride;weight=np.float32((cost[y,x-1]+cost[y,x])*np.float32(.5));back=1
            value=key+weight
            if value<distance[other]:
                if size==capacity:
                    if capacity>=max_frontier:raise MemoryError('Frontier workspace budget exceeded')
                    new_capacity=min(max_frontier,capacity*2)
                    nn=np.empty(new_capacity,np.int32);kk=np.empty(new_capacity,np.float64)
                    nn[:size]=nodes[:size];kk[:size]=keys[:size]
                    nodes,keys,capacity=nn,kk,new_capacity
                distance[other]=value;predecessor[other]=back
                size=_push(nodes,keys,size,other,value);peak=max(peak,size)
    if end<0:raise ValueError('No separating path')
    length=1;node=end
    while predecessor[node]:
        d=predecessor[node];node+=-stride if d==1 else stride if d==2 else -1 if d==3 else 1;length+=1
    points=np.empty((length,2),np.int32);node=end
    for i in range(length):
        points[i,0],points[i,1]=node//stride,node%stride+1;d=predecessor[node]
        if d:node+=-stride if d==1 else stride if d==2 else -1 if d==3 else 1
    return points,distance[end],visited,peak
