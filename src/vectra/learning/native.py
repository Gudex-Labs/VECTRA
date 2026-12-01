"""Eager Torch local updates. No autograd or CPU copies of model weights/traces.
Topology scalar metadata and optional semantic codebook remain host-owned.
"""
from .local_credit import LocalDelta
from .codes import SemanticUpdate
from ..network.topology import GroupStatistics
from ..numerics import clipnorm, epsilon, stable_norm, freeze


def check(b, name, *values):
    for value in values:
        if not b.finite(value):
            raise ValueError(f'{name} contains a non-finite value')


def local_deltas(rule, b, x, h, target, decoder, decoder_bias, *, weight_base=None):
    t = b.xp
    with b.guard():
        for a in (x,h,target,decoder,decoder_bias):
            if not b.owns(a) or a.dtype != b.dtype:
                raise ValueError('Local inputs must share backend and dtype')
        if (x.ndim != 2 or h.ndim != 2 or decoder.ndim != 2 or not x.shape[1]
                or not h.shape[1] or not decoder.shape[1] or len(x)!=len(h)
                or decoder.shape[0]!=h.shape[1] or target.shape!=(len(x),decoder.shape[1])
                or decoder_bias.shape!=(decoder.shape[1],)):
            raise ValueError('Invalid local dimensions')
        check(b,'local inputs',x,h,target,decoder,decoder_bias)
        if bool((h.abs()>1).any()):
            raise ValueError('Expected tanh activations')
        if not len(x):
            return LocalDelta(b.clone(weight_base) if weight_base is not None else b.zeros((h.shape[1],x.shape[1])),b.zeros((h.shape[1],)),
                b.zeros(decoder.shape),b.zeros(decoder_bias.shape),b.zeros(h.shape))
        e = target - (h @ decoder + decoder_bias)
        g = e @ decoder.T
        slope = 1-h*h
        if rule.mode == 'code_sgd' or (rule.mode == 'lce02' and rule.alpha == 0):
            u = g
        elif rule.mode == 'lce03':
            d = g*slope
            q = (d*slope) @ decoder
            a = (d*d).sum(dim=1,keepdim=True)
            den = (q*q).sum(dim=1,keepdim=True)+rule.damping*a
            check(b,'curvature',a,den)
            scale = t.where(den>0,a/t.where(den>0,den,t.ones_like(den)),t.zeros_like(den))
            u = g*scale.clamp(max=4.)
        else:
            gram = decoder.T @ decoder + rule.damping*b.eye(decoder.shape[1])
            check(b,'Gram',gram)
            v = t.linalg.solve(gram,e.T).T @ decoder.T
            if rule.mode == 'lce01':
                u = v
            else:
                scaled = v*(stable_norm(g,b,keepdims=True)/(stable_norm(v,b,keepdims=True)+epsilon(b.dtype)))
                u = (1-rule.alpha)*g+rule.alpha*scaled
        check(b,'credit',u)
        if rule.mode in ('lce02','lce03') and rule.credit_clip is not None:
            u = clipnorm(u,rule.credit_clip,b)
        delta = u*slope
        effective = delta
        if rule.mode in ('lce02','lce03') and rule.normalize_input:
            scale = (x*x).sum(dim=1,keepdim=True)/x.shape[1]
            check(b,'input norm',scale)
            effective = delta/scale.clamp(min=1.)
        n = len(x)
        product = effective.T @ x
        if weight_base is not None:
            from .fused_candidate import candidate
            weight = candidate(weight_base, product, rule.eta, n)
        else:
            weight = rule.eta*product/n
        result = (weight,rule.eta*effective.sum(dim=0)/n,
                  rule.mu*(h.T @ e)/n,rule.mu*e.sum(dim=0)/n,delta)
        check(b,'local deltas',*result)
        return LocalDelta(*result)


def topology_observe(topology,b,layer,group,x,delta,weight):
    """Only reduced scalar scores leave device; metadata is deliberately CPU-owned."""
    c=topology.config; edges=topology.neighbors[layer][group]
    old=topology.statistics.get((layer,group),GroupStatistics())
    scores,candidates=dict(old.edges),dict(old.candidates)
    for pos,source in enumerate(edges):
        block=weight[:,pos*c.d:(pos+1)*c.d]
        measured=((delta*(x[:,source]@block.T)).sum(dim=1)/c.d).abs().mean()
        check(b,'edge score',measured)
        scores[source]=.98*scores.get(source,0.)+.02*measured.item()
    cursor=old.cursor; rows=products=0
    for offset in range(c.groups):
        source=(cursor+offset)%c.groups
        if source in edges: continue
        measured=b.xp.linalg.vector_norm((delta.T@x[:,source])/len(x))/c.d
        check(b,'candidate score',measured)
        candidates[source]=.98*candidates.get(source,0.)+.02*measured.item()
        cursor=(source+1)%c.groups; rows=len(x); products=2*rows*c.d*c.d
        break
    return GroupStatistics(old.observations+len(x),old.last_rewire,cursor,tuple(sorted(scores.items())),
          tuple(sorted(candidates.items())),old.candidate_rows+rows,old.candidate_products+products)


def encode(model,ids,x):
    b=model.backend; c=model.config; book=model.codebook; t=b.xp
    bits=max(1,(c.vocab_size-1).bit_length())
    if c.code_mode=='permuted_binary':
        binary=b.array(book._book)[ids]
    else:
        shifts=t.arange(bits,device=b.device,dtype=t.int64)
        binary=(2*((ids[:,None] >> shifts)&1)-1).to(b.dtype)
    if book._semantic is not None:
        tail=b.array(book._semantic)[ids]
        if c.code_mode=="adaptive_semantic":
            n=b.array(book._counts)[ids].to(b.dtype)[:,None]
            tail=tail*(n/(n+16.))
        return t.cat((binary,.5*tail),dim=-1)
    if book._projection is not None:
        projection=x@b.array(book._projection)
        check(b,'context projection',projection)
        return t.cat((binary,.5*t.tanh(projection)),dim=-1)
    return binary


def semantic_update(model,ids,context):
    # Host-owned codebook is a deliberate boundary, not a weight/activation fallback.
    b=model.backend; book=model.codebook; t=b.xp
    projection=context@b.array(book._projection)
    check(b,'semantic projection',projection)
    activation=t.tanh(projection)
    observed,counts=t.unique(ids,sorted=True,return_counts=True)
    old=b.array(book._semantic)[observed]
    prior=b.array(book._counts)[observed]
    if bool((prior>t.iinfo(t.int64).max-counts).any()):
        raise OverflowError('Semantic counts exceed int64')
    if model.config.code_mode=="adaptive_semantic":
        rate=counts.to(b.dtype)/(prior+counts).to(b.dtype)
        values=t.stack([(1-rate[i])*old[i]+rate[i]*activation[ids==token].mean(dim=0) for i,token in enumerate(observed)]).clamp(-1,1)
    else:
        values=t.stack([.95*old[i]+.05*activation[ids==token].mean(dim=0) for i,token in enumerate(observed)])
    check(b,'semantic values',values)
    return SemanticUpdate(book,book.version,*(freeze(b.to_numpy(v).copy()) for v in (observed,values,prior+counts)))


def accumulator(model,rows,selected,y,embedding):
    from ..model import ModelUpdate
    b=model.backend; c=model.config; t=b.xp
    codes=b.zeros((len(y),c.code_size)); codes[selected]=encode(model,y[selected],embedding[selected])
    parameters,statistics={},{}
    credit_x=b.zeros((len(rows),c.groups,c.d))
    def collect(layer,layer_input,layer_trace):
        layer_x=layer_input.reshape(len(rows),c.groups,c.d)
        for j,observation in enumerate(layer_trace.groups):
            if observation is None: continue
            observed=observation.rows; wanted=selected[observed]; joined=observed[wanted]
            if not len(joined): continue
            group=model._groups[layer][j]; w=group.weight
            from .fused_candidate import enabled
            fused = w.is_cuda and c.dtype == "float32" and enabled("cuda")
            local=local_deltas(model.local_rule,b,observation.inputs[wanted],observation.activation[wanted],
                               codes[joined],group.decoder,group.decoder_bias,weight_base=w if fused else None)
            prefix=f'group.{layer}.{j}.'
            for attr in ('weight','bias','decoder','decoder_bias'):
                parameters[prefix+attr]=getattr(local,attr) if fused and attr=="weight" else getattr(group,attr)+getattr(local,attr)
            if layer==0:
                for i,source in enumerate(model.neighbors[layer][j]):
                    credit_x[joined,source]+=local.delta @ w[:,i*c.d:(i+1)*c.d]
            if not c.frozen_topology:
                statistics[(layer,j)]=topology_observe(model._topology,b,layer,j,layer_x[joined],local.delta,w)
    def finish(token_ids,context,final,logits):
        embedding=b.clone(model._embedding)
        for token in t.unique(token_ids[selected],sorted=True):
            same=selected & (token_ids==token)
            credit=credit_x[same].reshape(-1,c.width).mean(dim=0)
            # Use tensor index without reading token ID into Python.
            embedding[token.reshape(1)] += .01*clipnorm(credit,1.,b)
        active_logits=logits[selected]; targets=y[selected]; n=len(targets)
        shifted=active_logits-active_logits.amax(dim=1,keepdim=True)
        values=shifted.exp(); norm=values.sum(dim=1,keepdim=True)
        error=-values/norm
        error[t.arange(n,device=b.device),targets]+=1
        loss=norm[:,0].log()-shifted[t.arange(n,device=b.device),targets]
        check(b,'output loss and error',loss,error)
        parameters['embedding']=embedding
        parameters['head.weight']=model._head+.03*(final[selected].T@error)/n
        parameters['head.bias']=model._head_bias+.03*error.sum(dim=0)/n
        for name,value in parameters.items(): check(b,name,value)
        semantic=semantic_update(model,targets,context[selected]) if c.code_mode in ('binary_context_ema','adaptive_semantic') else None
        return ModelUpdate(model,model.version,tuple(parameters.items()),tuple(statistics.items()),semantic)
    return collect,finish
