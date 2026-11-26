"""Prospective evaluation of the fixed paired-sample attention correction."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from unittest.mock import patch

import torch

from evaluate import metrics
from huginn_runtime import article_panel
from layer_history import Layout,REV,ScheduledRead,WIKI_HASH,digest
from ouro_frontier import load_ouro
from paired_history import Reader


TEXT_ARMS = ("window","early","even_replay","top_two","importance","mass_only","paired_unit")
RETRIEVAL_ARMS = ("top_two","importance","mass_only","paired_unit")
COLORS = ("red","blue","green","white","black","gold","pink","gray")
NAMES = ("Alder","Birch","Cedar","Elm","Hazel","Maple","Oak","Willow")


def encoded(tok,text):
    return tok.backend_tokenizer.encode(text,add_special_tokens=False).ids


def book_passages(args,tok,purpose):
    records = json.loads(args.panel.read_text())["books"]
    if len(records)!=8 or len({r["name"] for r in records})!=8:
        raise ValueError("expected eight different books")
    for i,r in enumerate(records):
        data = (args.texts/Path(r["name"]).name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=r["sha256"]:
            raise ValueError("changed book text")
        text = data.decode("utf-8")
        origin = len(text)*(1 if purpose=="text" else 2)//3
        origin += random.Random(63431+i).randrange(2048)
        origin = text.index(" ",origin)+1
        material = text[origin:origin+24000]
        ids = encoded(tok,material)
        if len(ids)<2048:
            raise ValueError("short book passage")
        meta = dict(name=r["name"],generation=r["generation"],sha256=r["sha256"],char_offset=origin,
                    passage_sha256=hashlib.sha256(material.encode()).hexdigest())
        yield i,ids,meta


def natural_documents(args,tok):
    path = args.assets/"test.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=WIKI_HASH:
        raise ValueError("changed WikiText test")
    used = set()
    for ref in (args.earlier,args.recent):
        rows = [json.loads(s) for s in ref.read_text().splitlines()]
        if rows[-1]["kind"]!="complete":
            raise ValueError("incomplete article exclusion list")
        used.update(r["metadata"]["article"] for r in rows if r["kind"]=="document" and r["corpus"] in ("wiki","wiki_test"))
    articles = article_panel(path,tok,1024,8,63411,exclude_titles=used)
    books = book_passages(args,tok,"text")
    for i,((meta,ids),(book_id,tokens,bmeta)) in enumerate(zip(articles,books,strict=True)):
        if meta["article"] in used:
            raise ValueError("overlapping article")
        yield "wiki",i,ids,meta
        yield "pg19",book_id,torch.tensor(tokens[:1025]),bmeta


def queries(args,tok):
    color_ids = [encoded(tok," "+s) for s in COLORS]
    if any(len(x)!=1 for x in color_ids):
        raise ValueError(f"expected single-token answer colors: {color_ids}")
    color_ids = [x[0] for x in color_ids]
    palette = list(range(8))
    random.Random(63413).shuffle(palette)
    all_rows = []
    for i,filler,meta in book_passages(args,tok,"retrieval"):
        rng = random.Random(63440+i)
        names = rng.sample(NAMES,4)
        target,swap = i%4,(i+2)%4
        a,b = palette[i],palette[(i+3)%8]
        remaining = iter(rng.sample([j for j in range(8) if j not in (a,b)],2))
        mapping = [a if n==target else b if n==swap else next(remaining) for n in range(4)]
        tokens = encoded(tok,"A registry records a color for each named box. Read the notes and complete the last entry with its recorded color.\n")
        ending = encoded(tok,f"\nQuestion: According to the registry, what is the color assigned to the {names[target]} box?\nAnswer: The color assigned to the {names[target]} box is")
        cursor = 0
        slots = []
        for j,start in enumerate((160,544,928,1248)):
            count = start-len(tokens)
            tokens.extend(filler[cursor:cursor+count])
            cursor += count
            tokens.extend(encoded(tok,f"\nRegistry entry: The color assigned to the {names[j]} box is"))
            slots.append(len(tokens))
            tokens.append(color_ids[mapping[j]])
            tokens.extend(encoded(tok,".\n"))
        count = 1536-len(ending)-len(tokens)
        tokens.extend(filler[cursor:cursor+count])
        tokens.extend(ending)
        other = tokens.copy()
        s,t = slots[target],slots[swap]
        other[s],other[t] = other[t],other[s]
        if len(tokens)!=1536 or sum(x!=y for x,y in zip(other,tokens,strict=True))!=2:
            raise ValueError("invalid counterfactual prompt pair")
        info = dict(book=meta,names=names,target=names[target],slots=slots,swapped=[s,t])
        all_rows.extend([(i,0,torch.tensor(tokens),a,info),(i,1,torch.tensor(other),b,info)])
    return all_rows,color_ids


def predictions(model,source,x,layout,arm,seed,tail):
    if arm in ("window","early","even_replay"):
        read = ScheduledRead(arm,layout)
    else:
        read = Reader(layout,arm,seed,False)
    with patch.object(source,"eager_attention_forward",read):
        _,states,_ = model.model(input_ids=x,use_cache=False)
    if read.visits!=[4]*24:
        raise ValueError("incomplete student trajectory")
    return model.lm_head(states[-1][:,-tail:]).float()


def native(model,x,tail):
    _,states,_ = model.model(input_ids=x,use_cache=False)
    return {f"native{d}":model.lm_head(states[d-1][:,-tail:]).float() for d in (3,4)}


def natural(args,model,tok,source,write):
    layout = Layout(1024,args.device)
    for dn,(corpus,i,ids,meta) in enumerate(natural_documents(args,tok)):
        x,labels = ids[:-1][None].to(args.device),ids[-128:].to(args.device)
        write(kind="document",corpus=corpus,i=i,token_sha256=digest(ids),metadata=meta)
        logits = native(model,x,128)
        teacher = logits["native4"].log_softmax(-1)
        for arm in (*logits,*TEXT_ARMS):
            l = logits[arm] if arm in logits else predictions(model,source,x,layout,arm,634000+dn*1000,128)
            write(kind="article",corpus=corpus,i=i,arm=arm,**metrics(l.log_softmax(-1),teacher,labels))
        print("scored",corpus,i,flush=True)


def answer(logits,colors,gold):
    logits = logits[0,-1]
    scores = logits[colors]
    other = torch.arange(len(colors),device=colors.device)!=gold
    return dict(scores=scores.tolist(),correct=bool(scores.argmax().item()==gold),
                free_correct=bool(logits.argmax().item()==colors[gold].item()),
                free_id=logits.argmax().item(),margin=float(scores[gold]-scores[other].max()))


def retrieval(args,model,tok,source,write):
    tasks,colors = queries(args,tok)
    color_tensor = torch.tensor(colors,device=args.device)
    write(kind="answers",names=COLORS,ids=colors)
    success = {}
    for i,variant,ids,gold,meta in tasks:
        write(kind="prompt",i=i,variant=variant,token_sha256=digest(ids),gold=gold,metadata=meta)
    for i,variant,ids,gold,_ in tasks:
        for arm,l in native(model,ids[None].to(args.device),1).items():
            result = answer(l,color_tensor,gold)
            if arm=="native4":
                success[i,variant]=result["correct"]
            write(kind="answer",i=i,variant=variant,arm=arm,**result)
    pairs = sum(success[i,0] and success[i,1] for i in range(8))
    write(kind="native_gate",native_pairs=pairs,threshold=4)
    if pairs<4:
        return
    layout = Layout(1536,args.device)
    for i,variant,ids,gold,_ in tasks:
        for arm in RETRIEVAL_ARMS:
            l = predictions(model,source,ids[None].to(args.device),layout,arm,634300+i*1000,1)
            write(kind="answer",i=i,variant=variant,arm=arm,**answer(l,color_tensor,gold))
        print("scored retrieval",i,variant,flush=True)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    start = perf_counter()
    if json.loads(args.manifest.read_text())["revision"]!=REV:
        raise ValueError("unexpected weight revision")
    model,tok,source = load_ouro(args.ouro,args.device)
    with args.output.open("x",buffering=1) as out:
        def write(**r):
            out.write(json.dumps(r,allow_nan=False)+"\n")
        write(kind="setup",revision=REV,task=args.task,torch=str(torch.__version__),
              source_panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
              arms=TEXT_ARMS if args.task=="text" else RETRIEVAL_ARMS)
        (natural if args.task=="text" else retrieval)(args,model,tok,source,write)
        write(kind="complete",seconds=perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("text","retrieval"))
    for name in ("ouro","manifest","assets","texts","panel","earlier","recent","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--device",default="musa")
    main(p.parse_args())
