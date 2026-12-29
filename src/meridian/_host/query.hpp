// Placement on a fixed map: exact list ties, weighted feature products
// and the two small regularized chart solves. Each worker owns whole rows.
#pragma once
#include "array.hpp"
#include <optional>
namespace meridian::query {

static double squared(const float* x,const float* y,int d) {
    double value=0;
    for(int j=0;j<d;j++) {
        double t=double(x[j])-y[j];
        value+=t*t;
    }
    return value;
}

static void exact(const Call& a) {
    int n=a[0].rows(),d=a[0].cols(),m=a[1].rows();
    int again=a.n(0),w=a.n(1),k=a.n(2);
    require(k>0);
    auto x=a[0].mat<float>(n,d),q=a[1].mat<float>(m,d);
    auto rows=a[2].read<I>(again);auto lists=a[3].mat<Code>(m,w);
    auto end=a[4].read<int>(a[4].rows());auto ids=a[5].dest<I>(m,k);
    auto temp=scratch<double>(a.threads,k);
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,64)
    for(int r=0;r<again;r++) {
        I i=rows[r];
        auto v=ids+i*k;auto best=temp.get()+I(omp_get_thread_num())*k;
        std::fill_n(v,k,-1);std::fill_n(best,k,INFINITY);
        for(int t=0;t<w;t++) {
            int c=lists[i*w+t];
            for(int j=end[c];j<end[c+1];j++) {
                double dist=squared(q+i*d,x+I(j)*d,d);
                int s=k-1;
                auto earlier=[&](int p){return dist<best[p] || (dist==best[p] && j<v[p]);};
                if(!earlier(s)) continue;
                for(;s && earlier(s-1);s--) {best[s]=best[s-1];v[s]=v[s-1];}
                v[s]=j;best[s]=dist;
            }
        }
    }
}

static void distances(const Call& a) {
    int n=a.n(1),k=a.n(2),d=a.n(3),m=a[0].rows();
    require(a.n(4)==0 && a.n(5)==d && product(m,k)==a.d(0));
    auto x=a[0].mat<float>(m,d),y=a[1].mat<float>(n,d);
    auto ids=a[2].mat<I>(m,k);auto out=a[3].dest<double>(m,k);
    I lim=I(n)+m;
    for(I t=0;t<I(m)*k;t++) require(ids[t]>=0 && ids[t]<lim);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) for(int j=0;j<k;j++) {
        I slot=I(i)*k+j,p=ids[slot];
        out[slot]=squared(x+I(i)*d,p<n?y+p*d:x+(p-n)*d,d);
    }
}

// A tile contains one query, its neighbours, and the shift to the
// weighted origin. The same sequence of products is used for a table
// requested separately and for a chart solved on the same worker.
struct Features {
    static constexpr int width=256;
    const float *q,*x;
    int n,d,first;
    Features(const Buffer& queries,const Buffer& sources,int offset,int m):
        q(queries.mat<float>(queries.rows(),queries.cols())),
        x(sources.mat<float>(sources.rows(),queries.cols())),
        n(sources.rows()),d(queries.cols()),first(offset){
        require(m<=queries.rows()-first);
    }
    void form(int i,int k,const I* ids,const float* weight,float scale_q,float scale_x,float* block,float* u)const {
        require(k>0);
        I pitch=I(k)*(k+1);
        float factor_q=2.f/scale_q,factor_x=2.f/scale_x;
        auto query=q+I(first+i)*d;
        int best=0;float bw=weight[0];
        for(int j=1;j<k;j++) if(weight[j]>bw) { bw=weight[j]; best=j; }
        I pb=ids[best];
        std::fill_n(block,pitch,0.f);
        for(I b=0;b<d;b+=width) {
            int size=int(min(d-b,I(width)));
            auto anc=(pb<n?x+pb*d:q+(pb-n)*d)+b;
            auto shift=u+I(k)*width;
            std::fill_n(shift,size,0.f);
            for(int j=0;j<k;j++) {
                if(j==best) continue;
                I p=ids[j];
                auto src=(p<n?x+p*d:q+(p-n)*d)+b;
                float w=weight[j];
                for(int c=0;c<size;c++) shift[c]+=w*(.5f*src[c]-.5f*anc[c]);
            }
            for(int j=0;j<k;j++) {
                I p=ids[j];
                auto src=(p<n?x+p*d:q+(p-n)*d)+b;
                auto v=u+I(j)*width;float s=std::sqrt(weight[j]);
                for(int c=0;c<size;c++) {
                    float rel=j==best?0.f:(.5f*src[c]-.5f*anc[c]);
                    v[c]=s*((rel-shift[c])*factor_x);
                }
            }
            for(int c=0;c<size;c++) shift[c]=((.5f*query[b+c]-.5f*anc[c])-shift[c])*factor_q;
            for(int j=0;j<k;j++) {
                auto v=u+I(j)*width;
                for(int t=0;t<=j+1;t++) {
                    int l=t<=j?t:k;
                    auto z=u+I(l)*width;float sum=0;
                    for(int c=0;c<size;c++) sum+=v[c]*z[c];
                    block[I(j)*(k+1)+l]+=sum;
                }
            }
        }
    }
};
static void products(const Call& a) {
    int m=a.n(0),n=a.n(1),k=a.n(2),first=a.n(3),d=a.n(4);
    require(a.n(5)==0 && a.n(6)==d && k<INT32_MAX);
    require(k>0);
    Features data(a[0],a[1],first,m);
    require(data.d==d && data.n==n);
    auto ids=a[2].mat<I>(m,k);auto weight=a[3].mat<float>(m,k);
    I x_lim=I(data.n)+a[0].rows();
    for(I t=0;t<I(m)*k;t++) require(ids[t]>=0 && ids[t]<x_lim);
    auto scale_q=a[4].read<float>(m);auto scale_x=a[5].read<float>(m);I pitch=I(k)*(k+1);
    auto out=a[6].write<float>(product(pitch,m));
    I work=I(k+1)*Features::width;
    auto tile=scratch<float>(a.threads,work);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        auto u=tile.get()+I(omp_get_thread_num())*work;
        auto block=out+I(i)*pitch;
        data.form(i,k,ids+I(i)*k,weight+I(i)*k,scale_q[i],scale_x[i],block,u);
        for(int j=0;j<k;j++) for(int l=0;l<j;l++) block[I(l)*(k+1)+j]=block[I(j)*(k+1)+l];
    }
}

// Solve (A + ridge I) X = S by in-place Cholesky. Rounding must not
// push a pivot below the ridge. The unused triangle is not read.
static void solve(float* a,float* s,int k,int d,float ridge) {
    for(int j=0;j<k;j++) for(int l=0;l<=j;l++) {
        auto row=a+I(j)*k;auto prev=a+I(l)*k;
        float u=row[l]+(j==l?ridge:0.f);
        for(int t=0;t<l;t++) u-=row[t]*prev[t];
        row[l]=j==l?std::sqrt(max(u,ridge)):u/prev[l];
    }
    for(int j=0;j<k;j++) for(int c=0;c<d;c++) {
        float u=s[I(j)*d+c];
        for(int l=0;l<j;l++) u-=a[I(j)*k+l]*s[I(l)*d+c];
        s[I(j)*d+c]=u/a[I(j)*k+j];
    }
    for(int j=k-1;j>=0;j--) for(int c=0;c<d;c++) {
        float u=s[I(j)*d+c];
        for(int l=j+1;l<k;l++) u-=a[I(l)*k+j]*s[I(l)*d+c];
        s[I(j)*d+c]=u/a[I(j)*k+j];
    }
}
static void chart(const Call& a,bool fused) {
    int m=a.n(0),k=a.n(1),d=a.n(2);
    require(k>0 && k<INT32_MAX && d>0);
    I pitch=product(k,k+1);
    // A fused chart consumes only the lower triangle and the column of
    // query products. No m by k by (k+1) array is needed for this path.
    auto product_table=fused?nullptr:a[0].read<float>(product(m,pitch));
    std::optional<Features> data;
    I work=0;
    if(fused) {
        data.emplace(a[0],a[11],a.n(3),m);
        work=pitch+I(k+1)*Features::width;
    }
    auto panels=scratch<float>(a.threads,work);
    auto weight=a[1].mat<float>(m,k),reach=a[2].read<float>(m),scale_x=a[3].read<float>(m),near=a[4].read<float>(m);
    auto y=a[5].mat<float>(a[5].rows(),d);auto ids=a[6].mat<I>(m,k);
    auto origin=a[7].mat<float>(m,d),copy=a[8].read<float>(m);
    auto out=a[9].dest<float>(m,d),gram=a[10].opt_out<float>(product(m,I(d)*d));
    I y_lim=a[5].rows(),x_lim=fused?I(data->n)+a[0].rows():y_lim;
    for(I t=0;t<I(m)*k;t++) require(ids[t]>=0 && ids[t]<y_lim && (!fused || ids[t]<x_lim));
    I block=product(2*I(k),I(k)+d+1);
    require(block<=INT64_MAX-d);
    auto temp=scratch<float>(a.threads,block+d);
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        auto g=temp.get()+I(omp_get_thread_num())*(block+d),h=g+I(k)*k;
        auto v=h+I(k)*k,s=v+I(k)*d,w=s+I(k)*d,root=w+k,mean=root+k;
        const float* table;
        if(fused) {
            auto panel=panels.get()+I(omp_get_thread_num())*work;
            data->form(i,k,ids+I(i)*k,weight+I(i)*k,reach[i],scale_x[i],panel,panel+pitch);
            table=panel;
        }else table=product_table+I(i)*pitch;
        auto q=out+I(i)*d;
        float trace=0,squares=0,spread=0;
        for(int j=0;j<k;j++) {
            float p=weight[I(i)*k+j];
            squares+=p*p;root[j]=std::sqrt(p);
            trace+=table[I(j)*(k+1)+j];
            std::copy_n(table+I(j)*(k+1),j+1,g+I(j)*k);
        }
        for(int c=0;c<d;c++) {
            mean[c]=0;
            for(int j=0;j<k;j++) mean[c]+=sq(root[j])*y[ids[I(i)*k+j]*d+c];
            for(int j=0;j<k;j++) s[I(j)*d+c]=v[I(j)*d+c]=root[j]*(y[ids[I(i)*k+j]*d+c]-mean[c]);
        }
        for(int j=0;j<k;j++) {
            w[j]=0;
            for(int c=0;c<d;c++) w[j]+=(q[c]-mean[c])*v[I(j)*d+c];
            for(int l=0;l<=j;l++) {
                float p=0;
                for(int c=0;c<d;c++) p+=v[I(j)*d+c]*v[I(l)*d+c];
                h[I(j)*k+l]=p;
            }
            spread+=h[I(j)*k+j];
        }
        constexpr float tiny=std::numeric_limits<float>::min();
        if(1e-4f*spread>tiny) solve(h,w,k,1,1e-4f*spread);
        else std::fill_n(w,k,0.f);
        float ridge=trace*squares,own=1.f-copy[i],away=near[i]/reach[i];
        if(!(ridge>tiny) || !std::isfinite(ridge)) {
            for(int c=0;c<d;c++) q[c]=copy[i]*origin[I(i)*d+c]+own*q[c];
            if(gram) std::fill_n(gram+I(i)*d*d,I(d)*d,0.f);
            continue;
        }
        float ratio=scale_x[i]/reach[i];
        float share_step=1.f/std::hypot(ratio,away*std::sqrt(squares/trace));
        float share=ratio*share_step;
        solve(g,s,k,d,ridge);
        for(int c=0;c<d;c++) {
            float step_q=0,step_r=0;
            for(int j=0;j<k;j++) {
                float sjc=s[I(j)*d+c];
                step_q+=sjc*table[I(j)*(k+1)+k];
                step_r+=sjc*(ridge*w[j]);
            }
            q[c]=copy[i]*origin[I(i)*d+c]+own*(q[c]+share_step*step_q+share*(mean[c]-q[c]+step_r));
        }
        if(gram) {
            float f=own*share_step/reach[i];
            for(int c=0;c<d;c++) for(int e=0;e<d;e++) {
                float p=0;
                for(int j=0;j<k;j++) p+=s[I(j)*d+c]*(v[I(j)*d+e]-ridge*s[I(j)*d+e]);
                gram[(I(i)*d+c)*d+e]=f*f*p;
            }
        }
    }
}

// Local-mode ascent uses double precision for the gain comparison. The
// chart correction that follows operates on the original float map.
static void climb(const Call& a) {
    int m=a.n(0),n=a.n(1),k=a.n(2),d=a.n(3),steps=a.n(4),plain=a.n(5);
    int rows=a[0].rows();
    require(k>0 && d>0 && n<=rows);
    auto map=a[0].mat<float>(rows,d),radius=a[1].read<float>(rows);
    auto spacing=a[2].read<float>(rows),listed=a[3].read<float>(rows);
    auto ids=a[4].mat<I>(m,k); auto distance=a[5].mat<float>(m,k);
    auto out=a[6].dest<float>(m,d),origin=a[7].dest<float>(m,d);
    auto copy=a[8].write<float>(m),near=a[9].write<float>(m);
    double half=.5*std::sqrt(a.f(6));
    I fsize=I(3)*k,dsize=I(2)*d+k;
    auto points=scratch<const float*>(a.threads,k);
    auto floats=scratch<float>(a.threads,fsize);
    auto doubles=scratch<double>(a.threads,dsize);
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,64)
    for(int i=0;i<m;i++) {
        I worker=omp_get_thread_num();
        auto p=points.get()+worker*k;
        auto w=floats.get()+worker*fsize,r=w+k,gap=r+k;
        auto value=doubles.get()+worker*dsize,y=value+k,z=y+d;
        auto dist=distance+I(i)*k;
        bool blind=std::none_of(dist,dist+k,[](float x){return std::isfinite(x);});
        int count=0,first=0;bool known=false;float usual=0;
        for(int b=0;b<k;b++) {
            float e=dist[b];if(!blind && !std::isfinite(e)) continue;
            I id=ids[I(i)*k+b];
            p[count]=map+id*d;
            w[count]=e;r[count]=radius[id];
            gap[count]=std::pow(float(k)/(float(k)+listed[id]),.85f);
            bool fitted=id<n;
            if(!count || e<w[first] || (e==w[first] && (known!=fitted?fitted:p[count][0]<p[first][0]))) {
                first=count;usual=spacing[id];known=fitted;
            }
            count++;
        }
        float least=near[i]=w[first];
        if(blind) copy[i]=0;
        else if(least>0) copy[i]=usual>0?std::exp(-float(k)*(least/usual)*(least/usual)):0.f;
        else copy[i]=1;
        auto start=origin+I(i)*d;
        std::copy_n(p[first],d,start);
        for(int j=0;j<count;j++) {
            float u=blind?1.f:least>0?least/w[j]:float(w[j]==0);
            w[j]=gap[j]*u*u;
        }
        if(count>1) for(int j=0;j<count;j++) {
            int size=0;
            for(int b=0;b<count;b++) if(j!=b) {
                float g=0;for(int c=0;c<d;c++) g+=sq(p[j][c]-p[b][c]);
                gap[size++]=g;
            }
            int at=(count-2)/2;
            std::nth_element(gap,gap+at,gap+size);
            if(gap[at]>std::numeric_limits<float>::min()) r[j]=min(r[j],gap[at]);
        }
        auto norm=[&](const double* t,int j) {
            double sum=0;
            for(int c=0;c<d;c++) {double u=t[c]-p[j][c];sum+=u*u;}
            return max(sum/r[j],1e-30);
        };
        auto kept=[&](const double* t) {
            double s=0;
            for(int j=0;j<count;j++) s+=w[j]*std::erfc(half*std::log(norm(t,j)));
            return s;
        };
        double best=-1,part=1;
        for(int j=0;j<count;j++) {
            std::copy_n(p[j],d,y);
            value[j]=kept(y);best=max(best,value[j]);
        }
        int at=-1;
        for(int j=0;j<count;j++) if(value[j]>=(1.-1e-5)*best && (at<0 || p[j][0]<p[at][0])) at=j;
        if(at<0) {
            std::fill_n(out+I(i)*d,d,std::numeric_limits<float>::quiet_NaN());
            continue;
        }
        std::copy_n(p[at],d,y);
        double current=value[at];
        for(int b=0;b<steps;b++) {
            std::fill_n(z,d,0.);
            double total=0,edge=0;
            for(int j=0;j<count;j++) {
                double u=norm(y,j),l=half*std::log(u),e=w[j]*std::exp(-l*l),g=e/(u*r[j]);
                edge+=e;total+=g;
                for(int c=0;c<d;c++) z[c]+=g*(p[j][c]-y[c]);
            }
            if(!(edge>1e-7*current)) break;
            for(int c=0;c<d;c++) z[c]=y[c]+part*z[c]/total;
            double proposed=kept(z);
            if(proposed>current) {current=proposed;std::swap(y,z);}
            else part*=.5;
        }
        for(int b=0;b<plain;b++) {
            std::fill_n(z,d,0.);
            double total=0;
            for(int j=0;j<count;j++) {
                double u=1/(1+norm(y,j)),g=w[j]*u*u/r[j];
                total+=g;
                for(int c=0;c<d;c++) z[c]+=g*(p[j][c]-y[c]);
            }
            if(total>0 && std::isfinite(total)) for(int c=0;c<d;c++) y[c]+=z[c]/total;
        }
        for(int c=0;c<d;c++) out[I(i)*d+c]=float(plain?y[c]+copy[i]*(start[c]-y[c]):y[c]);
    }
}
// Parallel landmark placement for megascale projection & atlas transforms:
// weighted-KDE mode + Cauchy-IRLS + tiled dual k x k kernel-ridge MLS with
// overflow-safe monotone OOD attenuation alpha_tan = 1 / hypot(1, near / sqrt(trK)).
static void place_landmarks(const Call& a) {
    int m=a.n(0),n=a.n(1),d=a.n(2),k=a.n(3),od=a.n(4),steps=a.n(5),need_gram=a.n(6);
    require(m>=0 && n>0 && d>0 && k>=2 && od>0 && steps>=0);
    auto qx=a[0].mat<float>(m,d);
    auto xr=a[1].mat<float>(n,d);
    auto yr=a[2].mat<float>(n,od);
    auto ids=a[3].mat<I>(m,k);
    auto dist=a[4].mat<float>(m,k);
    auto weight=a[5].mat<float>(m,k);
    auto out_y=a[6].dest<float>(m,od);
    auto out_g=need_gram?a[7].write<float>(product(m,I(od)*od)):nullptr;
    for(I t=0;t<I(m)*k;t++) require(ids[t]>=0 && ids[t]<n);
    constexpr int tile_w=256;
    I fwork=I(k)*od + I(k)*k + I(k)*k + I(k)*k + 4*I(k) + I(k)*od + I(k)*od + I(k+2)*tile_w + 3*I(od);
    auto fbuf=scratch<float>(a.threads,fwork);
    auto dbuf=scratch<double>(a.threads,I(k));
    const float eps_f=std::numeric_limits<float>::epsilon();
    const float inf_f=std::numeric_limits<float>::infinity();
    #pragma omp parallel for num_threads(a.threads) schedule(static)
    for(int i=0;i<m;i++) {
        float* ptr=fbuf.get()+I(omp_get_thread_num())*fwork;
        float* nbr=ptr; ptr+=I(k)*od;
        float* r2=ptr; ptr+=I(k)*k;
        float* K=ptr; ptr+=I(k)*k;
        float* A=ptr; ptr+=I(k)*k;
        float* gc=ptr; ptr+=k;
        float* g=ptr; ptr+=k;
        float* sg=ptr; ptr+=k;
        float* rhs=ptr; ptr+=k;
        float* Yw=ptr; ptr+=I(k)*od;
        float* AY=ptr; ptr+=I(k)*od;
        float* Xw=ptr; ptr+=I(k)*tile_w;
        float* xbar=ptr; ptr+=tile_w;
        float* dxq=ptr; ptr+=tile_w;
        float* y=ptr; ptr+=od;
        float* dy=ptr; ptr+=od;
        float* row_tmp=ptr; ptr+=od;
        double* row_sort=dbuf.get()+I(omp_get_thread_num())*k;
        const I* id=ids+I(i)*k;
        const float* wi=weight+I(i)*k;
        const float* di=dist+I(i)*k;
        const float* qi=qx+I(i)*d;

        for(int j=0;j<k;j++) {
            const float* ysrc=yr+I(id[j])*od;
            for(int c=0;c<od;c++) nbr[I(j)*od+c]=ysrc[c];
        }
        float r2_max=0.f;
        for(int u=0;u<k;u++) {
            r2[I(u)*k+u]=0.f;
            for(int v=u+1;v<k;v++) {
                float s=0.f;
                for(int c=0;c<od;c++) { float t=nbr[I(u)*od+c]-nbr[I(v)*od+c]; s+=t*t; }
                r2[I(u)*k+v]=r2[I(v)*k+u]=s;
                if(s>r2_max) r2_max=s;
            }
        }
        // Harmonic-mean local bandwidth h2 matching xp.median (lower-median at (k-1)/2)
        int cnt_nn=0;
        float inv_sum=0.f;
        for(int u=0;u<k;u++) {
            for(int v=0;v<k;v++) row_sort[v]=double(r2[I(u)*k+v]);
            int mid=(k-1)/2;
            std::nth_element(row_sort,row_sort+mid,row_sort+k);
            float r2_loc=std::max(float(row_sort[mid]),1e-24f);
            float tol=std::max(r2_loc*eps_f,1e-24f);
            float best=inf_f;
            for(int v=0;v<k;v++) {
                float val=r2[I(u)*k+v];
                if(val>tol && val<best) best=val;
            }
            if(std::isfinite(best)) {
                cnt_nn++;
                inv_sum+=1.f/std::max(best,1e-12f);
            }
        }
        float h2=cnt_nn>0?float(cnt_nn)/std::max(inv_sum,1e-12f):(r2_max>1e-12f?r2_max:1.f);
        h2=std::max(h2,1e-12f);

        // 1. Weighted-KDE mode initialization (float64)
        int j_star=0;
        double best_kde=-1.0;
        double inv_h2=1.0/double(h2);
        for(int u=0;u<k;u++) {
            double acc=0.0;
            for(int v=0;v<k;v++) acc+=double(wi[v])/(1.0+double(r2[I(u)*k+v])*inv_h2);
            if(acc>best_kde) { best_kde=acc; j_star=u; }
        }
        for(int c=0;c<od;c++) y[c]=nbr[I(j_star)*od+c];

        // 2. Cauchy-IRLS
        auto eval_gc=[&]() {
            for(int j=0;j<k;j++) {
                float s=0.f;
                for(int c=0;c<od;c++) { float t=y[c]-nbr[I(j)*od+c]; s+=t*t; }
                gc[j]=wi[j]/(1.f+s/h2);
            }
        };
        eval_gc();
        for(int it=0;it<steps;it++) {
            float gs=0.f;
            for(int j=0;j<k;j++) gs+=gc[j];
            float inv_gs=1.f/std::max(gs,1e-12f);
            for(int c=0;c<od;c++) {
                float acc=0.f;
                for(int j=0;j<k;j++) acc+=gc[j]*nbr[I(j)*od+c];
                y[c]=acc*inv_gs;
            }
            eval_gc();
        }

        // 3. Tiled dual k x k kernel-ridge MLS with monotone (1 + near^2 / trK)^(-1/2)
        float gsum=0.f;
        for(int j=0;j<k;j++) gsum+=gc[j];
        float inv_gsum=1.f/std::max(gsum,1e-12f);
        for(int j=0;j<k;j++) { g[j]=gc[j]*inv_gsum; sg[j]=std::sqrt(g[j]); }
        std::fill_n(K,I(k)*k,0.f);
        std::fill_n(rhs,k,0.f);
        for(int b=0;b<d;b+=tile_w) {
            int sz=min(d-b,tile_w);
            std::fill_n(xbar,sz,0.f);
            for(int j=0;j<k;j++) {
                const float* xsrc=xr+I(id[j])*d+b;
                float gj=g[j];
                for(int c=0;c<sz;c++) xbar[c]+=gj*xsrc[c];
            }
            for(int c=0;c<sz;c++) dxq[c]=qi[b+c]-xbar[c];
            for(int j=0;j<k;j++) {
                const float* xsrc=xr+I(id[j])*d+b;
                float* xwj=Xw+I(j)*tile_w;
                float sgj=sg[j];
                float rsum=0.f;
                for(int c=0;c<sz;c++) {
                    float v=sgj*(xsrc[c]-xbar[c]);
                    xwj[c]=v;
                    rsum+=v*dxq[c];
                }
                rhs[j]+=rsum;
                for(int l=0;l<=j;l++) {
                    const float* xwl=Xw+I(l)*tile_w;
                    float ks=0.f;
                    for(int c=0;c<sz;c++) ks+=xwj[c]*xwl[c];
                    K[I(j)*k+l]+=ks;
                }
            }
        }
        float trK=0.f;
        for(int j=0;j<k;j++) {
            trK+=K[I(j)*k+j];
            for(int l=0;l<j;l++) K[I(l)*k+j]=K[I(j)*k+l];
        }
        float near=di[0];
        for(int j=1;j<k;j++) if(di[j]<near) near=di[j];
        float lam=std::max(trK/float(k),1e-12f);
        bool ok_mls=(trK>1e-12f) && (gsum>1e-12f) && std::isfinite(trK);
        float alpha_tan=ok_mls?float(1.0/std::hypot(1.0,double(near)/std::sqrt(double(std::max(trK,1e-12f))))):0.f;
        for(int j=0;j<k;j++) for(int c=0;c<od;c++) Yw[I(j)*od+c]=sg[j]*(nbr[I(j)*od+c]-y[c]);
        if(ok_mls) {
            std::copy_n(K,I(k)*k,A);
            solve(A,rhs,k,1,lam);
            bool fin=true;
            for(int c=0;c<od;c++) {
                float acc=0.f;
                for(int j=0;j<k;j++) acc+=Yw[I(j)*od+c]*rhs[j];
                dy[c]=acc;
                if(!std::isfinite(acc)) fin=false;
            }
            if(fin) {
                for(int c=0;c<od;c++) out_y[I(i)*od+c]=y[c]+alpha_tan*dy[c];
            } else {
                ok_mls=false;
                for(int c=0;c<od;c++) out_y[I(i)*od+c]=y[c];
            }
        } else {
            for(int c=0;c<od;c++) out_y[I(i)*od+c]=y[c];
        }
        if(need_gram) {
            float* gm=out_g+I(i)*od*od;
            if(!ok_mls) {
                std::fill_n(gm,I(od)*od,0.f);
            } else {
                std::copy_n(K,I(k)*k,A);
                std::copy_n(Yw,I(k)*od,AY);
                solve(A,AY,k,od,lam);
                float a2=alpha_tan*alpha_tan;
                // gm = a2 * AY^T * K * AY
                for(int r=0;r<od;r++) for(int s=0;s<od;s++) gm[I(r)*od+s]=0.f;
                for(int j=0;j<k;j++) {
                    for(int s=0;s<od;s++) {
                        float acc=0.f;
                        for(int l=0;l<k;l++) acc+=K[I(j)*k+l]*AY[I(l)*od+s];
                        row_tmp[s]=acc;
                    }
                    for(int r=0;r<od;r++) {
                        float ay_jr=AY[I(j)*od+r];
                        for(int s=0;s<od;s++) gm[I(r)*od+s]+=ay_jr*row_tmp[s];
                    }
                }
                for(int r=0;r<od*od;r++) gm[r]*=a2;
            }
        }
    }
}
// Parallel tiled exact top-k over IVF candidate lists for CPU AtlasIndex:
// avoids materializing (B, width, D) reference copies and (B, block, width) dot matrices.
static void atlas_topk(const Call& a) {
    int n=a.n(0),d=a.n(1),m=a.n(2),ntiles=a.n(3),blk=a.n(4),w=a.n(5),k=a.n(6);
    require(n>0 && d>0 && m>0 && ntiles>=0 && blk>0 && w>=k && k>0);
    auto x=a[0].mat<float>(n,d);
    auto q=a[1].mat<float>(m,d);
    auto users=a[2].mat<I>(ntiles,blk);
    auto idx=a[3].mat<I>(ntiles,w);
    auto norms=a[4].mat<float>(ntiles,w);
    auto out_id=a[5].dest<I>(ntiles*blk,k);
    auto out_val=a[6].dest<float>(ntiles*blk,k);
    for(I t=0;t<I(ntiles)*blk;t++) require(users[t]>=0 && users[t]<m);
    for(I t=0;t<I(ntiles)*w;t++) require(idx[t]>=0 && idx[t]<n);
    auto qbuf=scratch<float>(a.threads,I(blk)*d);
    auto qn_buf=scratch<float>(a.threads,blk);
    auto vbuf=scratch<float>(a.threads,I(blk)*k);
    auto ibuf=scratch<I>(a.threads,I(blk)*k);
    const float inf_f=std::numeric_limits<float>::infinity();
    #pragma omp parallel for num_threads(a.threads) schedule(dynamic,1)
    for(int b=0;b<ntiles;b++) {
        int tid=omp_get_thread_num();
        float* qb=qbuf.get()+I(tid)*blk*d;
        float* qn=qn_buf.get()+I(tid)*blk;
        float* topv=vbuf.get()+I(tid)*blk*k;
        I* topi=ibuf.get()+I(tid)*blk*k;
        const I* ub=users+I(b)*blk;
        const I* idb=idx+I(b)*w;
        const float* nb=norms+I(b)*w;
        for(int r=0;r<blk;r++) {
            const float* qr=q+I(ub[r])*d;
            float* dst=qb+I(r)*d;
            float s=0.f;
            for(int c=0;c<d;c++) { float v=qr[c]; dst[c]=v; s+=v*v; }
            qn[r]=s;
            float* tv=topv+I(r)*k;
            I* ti=topi+I(r)*k;
            for(int j=0;j<k;j++) { tv[j]=inf_f; ti[j]=0; }
        }
        for(int j=0;j<w;j++) {
            float nr=nb[j];
            if(!std::isfinite(nr)) continue;
            I cid=idb[j];
            const float* xr=x+I(cid)*d;
            int r=0;
            for(;r+3<blk;r+=4) {
                const float *q0=qb+I(r)*d, *q1=qb+I(r+1)*d, *q2=qb+I(r+2)*d, *q3=qb+I(r+3)*d;
                float s0=0.f,s1=0.f,s2=0.f,s3=0.f;
                for(int c=0;c<d;c++) {
                    float xv=xr[c];
                    s0+=q0[c]*xv; s1+=q1[c]*xv; s2+=q2[c]*xv; s3+=q3[c]*xv;
                }
                float ds[4]={qn[r]+nr-2.f*s0, qn[r+1]+nr-2.f*s1, qn[r+2]+nr-2.f*s2, qn[r+3]+nr-2.f*s3};
                for(int u=0;u<4;u++) {
                    float dv=ds[u];
                    float* tv=topv+I(r+u)*k;
                    if(dv<tv[k-1]) {
                        I* ti=topi+I(r+u)*k;
                        int pos=k-1;
                        while(pos>0 && dv<tv[pos-1]) { tv[pos]=tv[pos-1]; ti[pos]=ti[pos-1]; --pos; }
                        tv[pos]=dv; ti[pos]=cid;
                    }
                }
            }
            for(;r<blk;r++) {
                const float* qr=qb+I(r)*d;
                float s=0.f;
                for(int c=0;c<d;c++) s+=qr[c]*xr[c];
                float dv=qn[r]+nr-2.f*s;
                float* tv=topv+I(r)*k;
                if(dv<tv[k-1]) {
                    I* ti=topi+I(r)*k;
                    int pos=k-1;
                    while(pos>0 && dv<tv[pos-1]) { tv[pos]=tv[pos-1]; ti[pos]=ti[pos-1]; --pos; }
                    tv[pos]=dv; ti[pos]=cid;
                }
            }
        }
        for(int r=0;r<blk;r++) {
            std::copy_n(topi+I(r)*k, k, out_id+I(b*blk+r)*k);
            std::copy_n(topv+I(r)*k, k, out_val+I(b*blk+r)*k);
        }
    }
}
static bool execute(Name name,const Call& a) {
    if(name=="row_distances") distances(a);
    else if(name=="nearest_in_lists") exact(a);
    else if(name=="row_products") products(a);
    else if(name=="climb") climb(a);
    else if(name=="chart") chart(a,false);
    else if(name=="place_chart") chart(a,true);
    else if(name=="place_landmarks") place_landmarks(a);
    else if(name=="atlas_topk") atlas_topk(a);
    else return false;
    return true;
}
} // namespace meridian::query
