// Independent Lambertian reference for the verified 18 oriented unit-box instances.
// One cosine sample per vertex, next-event estimation to an unwindowed point lamp.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>
using namespace std;
constexpr double pi=3.141592653589793, eps=1e-6;
struct V {
    double x=0,y=0,z=0;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(V b)const{return {x*b.x,y*b.y,z*b.z};}
    V operator*(double b)const{return {x*b,y*b,z*b};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V unit()const{return *this*(1/sqrt(dot(*this)));}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
istream& operator>>(istream& s,V& v){return s>>v.x>>v.y>>v.z;}
struct Box{
    V p,h;double c,s;V rho;
    V local(V v)const{return {c*v.x+s*v.z,v.y,c*v.z-s*v.x};}
    V world(V v)const{return {c*v.x-s*v.z,v.y,c*v.z+s*v.x};}
} boxes[18];
struct RNG{
    uint64_t state;
    double rnd(){
        state+=0x9e3779b97f4a7c15ull;
        uint64_t x=state;
        x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
        x=(x^(x>>27))*0x94d049bb133111ebull;
        return ((x^(x>>31))>>11)*0x1p-53;
    }
    V cosine(V n){
        V u=n.cross(fabs(n.y)>.8?V{1,0,0}:V{0,1,0}).unit(), v=n.cross(u);
        double a=2*pi*rnd(),r=rnd();
        return (u*cos(a)+v*sin(a))*sqrt(r)+n*sqrt(1-r);
    }
};
struct Hit{V p,n,rho;};
bool trace(V p,V d,double t,Hit* hit){
    bool found=false;
    for(const Box &b:boxes){
        V o=b.local(p-b.p), q=b.local(d);
        V inv={1/q.x,1/q.y,1/q.z};
        V a=(b.h*-1-o)*inv,f=(b.h-o)*inv;
        double x=min(a.x,f.x),y=min(a.y,f.y),z=min(a.z,f.z);
        double lo=max(x,max(y,z)), hi=min(max(a.x,f.x),min(max(a.y,f.y),max(a.z,f.z)));
        if(lo<=0 || lo>hi || lo>=t)continue;
        if(!hit)return true;
        t=lo;found=true;
        V normal=lo==x?V{-copysign(1.,q.x),0,0}:lo==y?V{0,-copysign(1.,q.y),0}:V{0,0,-copysign(1.,q.z)};
        *hit={p+d*t,b.world(normal),b.rho};
    }
    return found;
}
int main(int argc,char**argv){
    if(argc!=5)return 1;
    V eye,target,lamp,power;double fovy;
    cin>>eye>>target>>fovy>>lamp>>power;
    for(auto& b:boxes)cin>>b.p>>b.h>>b.c>>b.s>>b.rho;
    if(!cin)return 2;
    V first=eye;
    double dx=atof(argv[4]);
    eye.x+=dx;target.x+=dx;
    const V f=(target-eye).unit(),u=f.cross({0,1,0}).unit(),v=u.cross(f);
    double scale=tan(fovy*pi/360.);
    int spp=atoi(argv[1]);uint64_t seed=strtoull(argv[2],nullptr,10);
    constexpr int N=160*90;
    vector<V> output(N*5);
    atomic<int> next{0},missed{0};
    auto run=[&](){
        for(int i;(i=next++)<N;){
            RNG rng{seed+i*0x6a09e667f3bcc909ull};
            V* out=&output[i*5];
            for(int sample=0;sample<spp;sample++){
                double x=(i%160+(sample%8+rng.rnd())/8.-80)/45.;
                double y=(45-(i/160+(sample/8%8+rng.rnd())/8.))/45.;
                V ray=(f+(u*x+v*y)*scale).unit();
                Hit h;
                if(!trace(eye,ray,1000,&h)){missed++;continue;}
                V beta=h.rho;
                out[0]=out[0]+beta;
                // Fraction of this block hidden from or outside the starting view.
                V q=h.p-first;
                double z=q.dot(f);
                bool outside=z<=0 || abs(q.dot(v))>=z*scale || abs(q.dot(u))>=z*scale*16/9;
                bool hidden=!outside && trace(first,q,1-1e-5,nullptr);
                out[3]=out[3]+V{double(outside),double(hidden),double(outside||hidden)};
                for(int bounce=1;bounce<=2;bounce++){
                    V start=h.p+h.n*eps;
                    V dir=rng.cosine(h.n);
                    if(!trace(start,dir,1000,&h)){missed++;break;}
                    beta=beta*h.rho;
                    V L=lamp-h.p;
                    double cosd=h.n.dot(L);
                    if(cosd>0){
                        double d2=L.dot(L);
                        V p=h.p+h.n*eps;
                        if(!trace(p,lamp-p,1,nullptr)){
                            V E=beta*power*(cosd/(pi*d2*sqrt(d2)));
                            int k=bounce<=2?bounce:bounce<=4?3:4;
                            out[k]=out[k]+E;
                        }
                    }
                    if(bounce>=4){
                        if(rng.rnd()>.72)break;
                        beta=beta*(1/.72);
                    }
                }
            }
            for(int k=0;k<5;k++)out[k]=out[k]*(1./spp);
        }
    };
    vector<thread> pool;
    for(int k=0;k<4;k++)pool.emplace_back(run);
    for(auto& t:pool)t.join();
    cerr<<spp<<" samples per block, missed segments "<<missed<<endl;
    auto file=fopen(argv[3],"wb");if(!file)return 3;
    fwrite(output.data(),sizeof(V),output.size(),file);fclose(file);
}
