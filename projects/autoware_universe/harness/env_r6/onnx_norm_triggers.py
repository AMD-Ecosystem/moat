import sys, onnx, glob, os
T = {"LayerNormalization","InstanceNormalization","GroupNormalization","MeanVarianceNormalization","ReduceMean","SimplifiedLayerNormalization","SkipLayerNormalization","SkipSimplifiedLayerNormalization"}
def walk(g, out):
    for n in g.node:
        out[n.op_type] = out.get(n.op_type, 0) + 1
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH: walk(a.g, out)
            for sg in a.graphs: walk(sg, out)
for p in sorted(glob.glob(sys.argv[1] + "/**/*.onnx", recursive=True)):
    m = onnx.load(p, load_external_data=False)
    ops = {}
    walk(m.graph, ops)
    hit = {k: v for k, v in ops.items() if k in T}
    print(os.path.relpath(p, sys.argv[1]), hit if hit else "-")
