// Exact earliest finish for three ordered decoder prefixes and an independent prefill sequence.
#include <algorithm>
#include <cstdint>
#include <vector>

using Clock = std::int64_t;
struct Work {Clock width, heads, latest, draft_body;}; // A zero width denotes a separate draft purchase.
struct Prefill {Clock release, cost, latest;};

extern "C" int prefix_calendar(const Prefill* pref,int count,const int* gates,
                               const Work* a,int na,const Work* b,int nb,const Work* c,int nc,
                               const Clock* core,const Clock* head,int mix_draft,std::uint8_t* output) {
    constexpr Clock infinity=Clock{1}<<58;
    const int stride[]={ (nb+1)*(nc+1),nc+1,1};
    const int layer=(na+1)*stride[0];
    const std::size_t states=static_cast<std::size_t>(count+1)*layer;
    std::vector<Clock> finish(states,infinity);
    std::vector<std::uint8_t> parent(states);
    finish[0]=0;
    for(int p=0;p<=count;++p) for(int i=0;i<=na;++i) for(int j=0;j<=nb;++j) for(int k=0;k<=nc;++k) {
        const std::size_t index=static_cast<std::size_t>(p)*layer+i*stride[0]+j*stride[1]+k;
        const Clock now=finish[index];
        if(now==infinity) continue;
        if(p<count) {
            const Clock t=std::max(now,pref[p].release)+pref[p].cost;
            if(t<=pref[p].latest && t<finish[index+layer]) {
                finish[index+layer]=t;
                parent[index+layer]=8;
            }
        }
        const Work* next[]={i<na && p>gates[0]? a+i:nullptr,
                            j<nb && p>gates[1]? b+j:nullptr,k<nc && p>gates[2]? c+k:nullptr};
        for(int mask=1;mask<8;++mask) {
            Clock width=0,heads=0,latest=infinity,draft=0;
            int increment=0;
            bool valid=true,has_draft=false;
            for(int r=0;r<3;++r) if(mask&(1<<r)) {
                if(!next[r]) {valid=false; break;}
                width+=next[r]->width;
                heads+=next[r]->heads;
                if(!next[r]->width) {
                    if(has_draft) {valid=false; break;}
                    has_draft=true;
                    draft=next[r]->draft_body;
                }
                latest=std::min(latest,next[r]->latest);
                increment+=stride[r];
            }
            if(!valid || width>64 || heads>64 || (has_draft && width && !mix_draft)) continue;
            const Clock t=now+std::max(core[width],draft)+head[heads];
            if(t<=latest && t<finish[index+increment]) {
                finish[index+increment]=t;
                parent[index+increment]=static_cast<std::uint8_t>(mask);
            }
        }
    }
    if(finish.back()==infinity) return 0;
    int n=0;
    for(std::size_t pos=states-1;pos;) {
        const int m=parent[pos];
        output[n++]=m;
        if(m==8) pos-=layer;
        else for(int r=0;r<3;++r) if(m&(1<<r)) pos-=stride[r];
    }
    std::reverse(output,output+n);
    return n;
}

// Reverse proof: latest possible start of each suffix. A release lower bound can delete a transition.
extern "C" Clock latest_prefix(const Prefill* pref,int count,const int* gates,const Work* a,int na,
                               const Work* b,int nb,const Work* c,int nc,const Clock* core,const Clock* head,
                               int mix_draft) {
    const int n[]={na,nb,nc};
    const Work* todo[]={a,b,c};
    const int step[]={(nb+1)*(nc+1),nc+1,1};
    const int plane=(na+1)*step[0];
    std::vector<Clock> latest(static_cast<std::size_t>(plane)*(count+1),-1);
    latest.back()=Clock{1}<<59;
    for(int p=count;p>=0;--p) for(int x=na;x>=0;--x) for(int y=nb;y>=0;--y) for(int z=nc;z>=0;--z) {
        const int current[]={x,y,z};
        const std::size_t ix=static_cast<std::size_t>(p)*plane+x*step[0]+y*step[1]+z;
        if(ix==latest.size()-1) continue;
        Clock best=-1;
        if(p<count) {
            const Clock start=std::min(latest[ix+plane],pref[p].latest)-pref[p].cost;
            if(start>=pref[p].release) best=start;
        }
        for(int subset=1;subset<=7;++subset) {
            std::size_t next=ix;
            int width=0,heads=0;
            Clock due=Clock{1}<<59,draft=0;
            bool has_draft=false;
            for(int r=0;r<3;++r) if(subset&(1<<r)) {
                if(current[r]==n[r] || p<=gates[r]) { width=-1; break; }
                const auto op=todo[r][current[r]];
                due=std::min(due,op.latest);
                width+=static_cast<int>(op.width);
                heads+=static_cast<int>(op.heads);
                if(!op.width) {
                    if(has_draft) {width=-1; break;}
                    has_draft=true;
                    draft=op.draft_body;
                }
                next+=step[r];
            }
            if(width<0 || width>64 || heads>64 || (has_draft && width && !mix_draft) || latest[next]<0) continue;
            best=std::max(best,std::min(latest[next],due)-head[heads]-std::max(core[width],draft));
        }
        latest[ix]=best;
    }
    return latest[0];
}
