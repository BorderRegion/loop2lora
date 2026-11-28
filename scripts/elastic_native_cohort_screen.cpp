// Fast screen of booked_order's two existing native policies. Every kept
// calendar is independently rebuilt in Python before it counts as a witness.
#include <algorithm>
#include <array>
#include <cstdint>

using Ns = std::int64_t;
constexpr int limit = 20;
constexpr Ns infinity = Ns{1} << 55;
struct Offer { Ns id, release, due, gap, price, depth, length; };
struct Lane { Ns due=0, queued=0; int words=0, levels=0; };

extern "C" Ns native_cohort(const Offer* jobs, int n, const Ns* core, const Ns* head,
                            int late, int quantum, int capacity, Ns* trace) {
    if (n <= 0 || n > limit || (quantum!=1 && quantum!=4)) return -1;
    int used=0;
    bool overflow=false;
    auto record=[&](int action, Ns finish) {
        if (!capacity) return;
        if (used>=capacity) { overflow=true; return; }
        trace[2*used]=action;
        trace[2*used+1]=finish;
        ++used;
    };
    std::array<Lane,limit> lanes{};
    std::array<Ns,limit> last_start{}, tail{}, deadline{};
    Ns next=infinity;
    for (int i=n-1; i>=0; --i) {
        next=std::min(next,jobs[i].due)-jobs[i].price;
        if (next < jobs[i].release) return -1;
        last_start[i]=next;
        lanes[i].due=jobs[i].due;
    }
    auto emit=[&](int i,Ns now) {
        auto& l=lanes[i];
        const Ns gap=jobs[i].gap;
        if (l.queued && l.due<=now) {
            const Ns sent=std::min(l.queued,(now-l.due)/gap+1);
            l.queued-=sent;
            l.due+=sent*gap;
        }
        ++l.queued;
        if (now>=l.due || l.queued==32) {
            l.due=now+gap;
            --l.queued;
        }
        ++l.words;
    };
    Ns now=0;
    int admitted=0;
    for (;;) {
        std::array<int,limit> active{};
        int m=0;
        for (int i=0;i<admitted;++i) if (lanes[i].words<jobs[i].length) {
            active[m++]=i;
            tail[i]=(jobs[i].depth-lanes[i].levels)*core[1]+head[1];
            deadline[i]=lanes[i].due+lanes[i].queued*jobs[i].gap;
        }
        if (!m && admitted==n) return overflow ? -2 : now;
        std::sort(active.begin(),active.begin()+m,[&](int a,int b) {
            const Ns l=deadline[a]-tail[a], r=deadline[b]-tail[b];
            return l==r ? jobs[a].id<jobs[b].id : l<r;
        });
        int picked=0;
        Ns finish=infinity;
        for (int k=m;k>0;--k) {
            int heads=0;
            for (int j=0;j<k;++j) heads+=lanes[active[j]].levels+quantum==jobs[active[j]].depth;
            const Ns end=now+quantum*core[k]+head[heads];
            bool safe=true;
            for (int j=0;j<m;++j) {
                const int i=active[j];
                const Ns left=jobs[i].depth-lanes[i].levels-quantum*(j<k);
                if (end+(left?left*core[1]+head[1]:0)>deadline[i]) { safe=false; break; }
            }
            if (safe) { picked=k; finish=end; break; }
        }
        if (admitted<n) {
            const auto& o=jobs[admitted];
            if (now>last_start[admitted]) return -1;
            const bool can_decode=picked && finish<=last_start[admitted];
            if (now<o.release && (!m || !can_decode)) now=o.release;
            const Ns stop=now+o.price;
            bool safe=now>=o.release && (!late || !can_decode);
            for (int j=0;safe && j<m;++j) {
                int i=active[j];
                safe=stop+tail[i]<=deadline[i];
            }
            if (safe) { now=stop; record(-admitted-1,now); emit(admitted++,now); continue; }
            if (!can_decode) return -1;
        }
        if (!picked) return -1;
        now=finish;
        int mask=0;
        for (int j=0;j<picked;++j) {
            const int i=active[j];
            mask|=1<<i;
            lanes[i].levels+=quantum;
            if (lanes[i].levels==jobs[i].depth) { lanes[i].levels=0; emit(i,now); }
        }
        record(mask,now);
    }
}
