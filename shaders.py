"""All GLSL shaders."""

import body_shape

HEAD = '''#version 330
uniform float flipped;            // 1 in mirrored images: front and back faces are swapped there
#define IS_FRONT (gl_FrontFacing!=(flipped>.5))
'''

LIGHTING = '''
uniform sampler2D env;
uniform vec4 shadows[40];      // balls (centre, radius) that block ambient light
uniform int n_shadows;
uniform vec3 camera_pos;
const vec3 FOG = vec3(.012,.026,.045);
uniform float blackout;            // ceiling light: 1 = on, 0 = blackout
uniform vec4 lamp; uniform vec3 lamp_dir;       // flashlight: position and strength, direction
vec3 flashlight(vec3 p, vec3 n){
    if(lamp.w<.01) return vec3(0.); vec3 l=lamp.xyz-p; float d=length(l); l/=d; float k=dot(-l,lamp_dir), halo=smoothstep(.80,.985,k), core=smoothstep(.955,.99,k);
    return vec3(.86,.94,1.)*lamp.w*(halo*.45+core)*(.22+.78*max(dot(n,l),0.))*20./(2.+d*d*.42);
}
vec3 lamp_gloss(vec3 p, vec3 r, float hard){ if(lamp.w<.01) return vec3(0.); vec3 l=normalize(lamp.xyz-p); return vec3(.86,.94,1.)*lamp.w*smoothstep(.86,.985,dot(-l,lamp_dir))*pow(max(dot(r,l),0.),hard); }
vec3 env_light(vec3 d, float lod){
    vec2 uv = vec2(atan(d.x,d.y)/6.2831853+.5, asin(clamp(d.z,-1.,1.))/3.1415927+.5);
    vec3 c = textureLod(env, uv, lod).rgb; return c*c*6.*blackout;
}
float occlusion(vec3 p, vec3 n, float is_own){
    float a = 1.;
    for(int i=0;i<n_shadows;i++){ vec3 v = shadows[i].xyz-p; float l2 = dot(v,v), r = shadows[i].w;
        if(l2 > r*r*30. || l2 < r*r*is_own) continue;
        a *= 1.-clamp(dot(n,v)/sqrt(l2),0.,1.)*min(1., r*r/l2)*.9*(is_own>0.?smoothstep(r*r*is_own,r*r*is_own*1.9,l2):1.); }
    return a;
}
vec3 fog(vec3 c, vec3 p){ return mix(FOG*blackout, c, exp(-max(distance(p,camera_pos)-6.,0.)*.026)); }
// diffuse light for moving things: panorama + two ceiling strips + a little light from the camera
vec3 diffuse(vec3 p, vec3 n){
    vec3 e = env_light(n, 7.)*1.15;
    for(int i=0;i<2;i++){ vec3 l = vec3((i==0?-3.18:3.18)-p.x, 0., 3.18-p.z); float d = length(l);
        e += blackout*vec3(.42,.74,1.)*max(dot(n,l/d)*.8+.2,0.)*1.0/d; }
    vec3 k = normalize(camera_pos+vec3(-1.2,0.,.9)-p); e += blackout*vec3(.75,.85,1.)*max(dot(n,k),0.)*.42;
    return e+flashlight(p,n)*.9;
}
'''

CHARACTER_V = HEAD + body_shape.GLSL + '''
uniform vec3 camera_pos; uniform mat4 p3d_ViewProjectionMatrix; uniform vec4 bones[72]; uniform vec3 player_pos; uniform vec4 spring[5]; uniform float boot_to; uniform float net_to;
in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec2 p3d_MultiTexCoord0; in vec4 gi; in vec4 gw; in vec4 kl;
out vec4 cut; out vec3 wp; out vec3 wn; out vec2 uv; out vec3 rest_pos; out vec3 rest_normal; out float notch; out float pressure;
// How much a point swings along: fully at the tip in front, not at all at the ribcage and on the breastbone
float soft(vec3 p){ float x=abs(p.x); return smoothstep(.112,.028,distance(vec3(x,p.yz),vec3(.072,.220,1.232)))*smoothstep(.002,.034,x)*smoothstep(.10,.215,p.y); }
float soft_po(vec3 p){ float x=abs(p.x); return smoothstep(.135,.030,distance(vec3(x,p.yz),vec3(.072,-.020,.885)))*smoothstep(.004,.040,x)*smoothstep(.065,-.015,p.y); }
void main(){
    vec4 a=vec4(0),b=vec4(0),c=vec4(0);
    for(int i=0;i<4;i++){ int k=int(gi[i]+.5)*3; a+=bones[k]*gw[i]; b+=bones[k+1]*gw[i]; c+=bones[k+2]*gw[i]; }
    vec4 p=vec4(p3d_Vertex.xyz,1.);
    // jiggle in the rest pose: depends on the position only, so skin and clothing move exactly alike
    vec3 index=p3d_Normal; if(fabric==0) p.xyz-=index*.0065*smoothstep(boot_to+.012,boot_to-.004,p.z);      // below boots and stockings the suit fits more tightly
    if(fabric==1) p.xyz-=index*.0016*smoothstep(net_to+.004,net_to-.012,p.z);      // nets and nylon lie on top of the skin, not in it
    if(fabric==6) p.xyz+=spring[2].xyz*pow(smoothstep(1.56,1.34,p.z),1.3)*smoothstep(.05,.0,p.y);
    else {
        vec3 o=p.x<0.?spring[0].xyz:spring[1].xyz; float g=soft(p.xyz);
        if(g>0.){                                 // each side has a spring of its own; the normal tilts along so that the light moves too
            vec2 e=vec2(.004,0.); vec3 dg=(vec3(soft(p.xyz+e.xyy),soft(p.xyz+e.yxy),soft(p.xyz+e.yyx))-g)/e.x;
            index=normalize(index-dg*dot(o,index)); p.xyz+=o*g;
        }
        vec3 q=p3d_Vertex.xyz; g=soft_po(q);
        if(g>0.){                                 // bottom: the same, left and right separately
            o=q.x<0.?spring[3].xyz:spring[4].xyz; vec2 e=vec2(.004,0.); vec3 dg=(vec3(soft_po(q+e.xyy),soft_po(q+e.yxy),soft_po(q+e.yyx))-g)/e.x;
            index=normalize(index-dg*dot(o,index)); p.xyz+=o*g;
        }
        if(dot(shape[0],shape[0])+dot(shape[1],shape[1])+dot(shape[2],shape[2])>1e-6){       // chosen body shape; normal via the derivative of the field
            vec3 b0=p3d_Vertex.xyz, f0=body_shape(tight_shape(b0)), jx=body_shape(tight_shape(b0+vec3(.004,0,0)))-f0, jy=body_shape(tight_shape(b0+vec3(0,.004,0)))-f0, jz=body_shape(tight_shape(b0+vec3(0,0,.004)))-f0;
            p.xyz+=f0-b0; index=normalize(cross(jy,jz)*index.x+cross(jz,jx)*index.y+cross(jx,jy)*index.z);
        }
    }
    wp=vec3(dot(a,p),dot(b,p),dot(c,p))+player_pos;
    wn=vec3(dot(a.xyz,index),dot(b.xyz,index),dot(c.xyz,index));
    rest_normal=p3d_Normal; cut=kl; notch=0.; pressure=0.; if(shape[0].y<0.){ pressure=smoothstep(0.,.012,tightness(vec3(abs(p3d_Vertex.x),p3d_Vertex.yz))); cut.x=cut_edge(p3d_Vertex.xyz,cut.x); notch=shadows(p3d_Vertex.xyz); } uv=p3d_MultiTexCoord0; rest_pos=p3d_Vertex.xyz; gl_Position=p3d_ViewProjectionMatrix*vec4(wp,1.);
    if(fabric==3){                 // what is worn inside a shoe must not poke through: the shoe counts as 5 mm closer to the eye than it is
        vec4 closer=p3d_ViewProjectionMatrix*vec4(wp+normalize(camera_pos-wp)*.005,1.); if(closer.w>.02 && gl_Position.w>.02) gl_Position.z=closer.z/closer.w*gl_Position.w; }
}'''

CHARACTER_F = HEAD + LIGHTING + '''
uniform vec4 around_eye[4];      // balls the camera is in or right in front of: centre, radius (0 = none)
uniform sampler2D image; uniform int fabric; uniform vec3 offset; uniform vec4 measure; uniform vec4 measure2; uniform vec4 zk; uniform vec4 xk;
uniform float net_to; uniform vec4 color[4]; uniform vec4 kind[4]; uniform vec4 skin_tone; uniform float oil; uniform float sheer; uniform vec4 hair_tone; uniform float mask; uniform float studio; uniform float pov; uniform float shaft_to; uniform float stocking_to; uniform float boot_to;
in vec4 cut; in vec3 wp; in vec3 wn; in vec2 uv; in vec3 rest_pos; in vec3 rest_normal; in float notch; in float pressure; out vec4 frag_color;
float lin(float x,float a,float b,float u,float v){ return mix(u,v,clamp((x-a)/(b-a),0.,1.)); }
void suit(out vec3 z){
    vec3 m=vec3(-(rest_pos.x-offset.x), rest_pos.z-offset.z, rest_pos.y-offset.y)*10.;   // pattern coordinates
    float X=abs(m.x), Y=m.y, Z=m.z, yv=measure.x, yn=measure.y, nk=measure.z, ya=measure.w, waist=measure2.x, knee=measure2.y, hip=measure2.z, foot=measure2.w;
    float dark_level=-1.; z=vec3(1,0,0);
    if(Y>waist+.6){
        float zi=lin(Y,waist,nk,zk.w,.114), t=clamp((Y-yv)/(yn-yv),0.,1.3), k=clamp((Y-ya)/(nk-ya),0.,1.);
        float v = Z>zi ? (Y>yv ? .86*pow(t,.72) : (Y-yv)*.6)-X : -1.;
        float s = max(v, X-(1.58-.47*pow(k,.8)));
        float hem = Y-(3.34+.258*(1.7-Z));
        if(s>0. || hem<0.) discard;
        dark_level=max(s+.085, .13-hem);
    } else {
        float zc = Y<knee ? lin(Y,foot,knee,zk.x,zk.y) : (Y<hip ? lin(Y,knee,hip,zk.y,zk.z) : lin(Y,hip,waist,zk.z,zk.w));
        float lx = Y<knee ? lin(Y,foot,knee,xk.x,xk.y) : lin(Y,knee,hip,xk.y,xk.z);
        lx = mix(lx,.55,smoothstep(hip-.4,hip+.5,Y));
        float w=degrees(atan(abs(Z-zc),X-lx));
        float end=smoothstep(knee-1.7,knee-1.1,Y);
        dark_level=(34.*end-w)/40.;
        float top = Z<-.3 ? lin(Z,-.8,-.3,1.84,1.86) : (Z<.5 ? lin(Z,-.3,.5,1.86,1.42) : lin(Z,.5,1.25,1.42,1.06));
        dark_level=max(dark_level,.26-(top-Y)); dark_level=max(dark_level,(foot+.75)-Y);
        float st=min(2.2-abs(w-37.), min((hip-.9-Y)*20.,(Y-knee-.3)*20.));
        if(st>0.) z=vec3(0,0,1);
    }
    float f=max(fwidth(dark_level),1e-4); if(z.z<.5) z=vec3(1.-smoothstep(-f,f,dark_level),smoothstep(-f,f,dark_level),0);
}
float noise(vec3 p){ vec3 i=floor(p), f=fract(p); f=f*f*(3.-2.*f); float s=0.;
    for(int k=0;k<8;k++){ vec3 o=vec3(k&1,(k>>1)&1,(k>>2)&1), w=mix(1.-f,f,o); s+=w.x*w.y*w.z*fract(sin(dot(i+o,vec3(127.1,311.7,74.7)))*43758.5453); } return s; }
// fabric: weights = share of the four zones
// Surface slope of a distance (m) stored at the mesh points: points to the inside of the fabric
vec3 slope(float s, vec3 n){ vec3 px=dFdx(wp), py=dFdy(wp), a=cross(py,n), b=cross(n,px); float d=dot(px,a); return (a*dFdx(s)+b*dFdy(s))/(abs(d)<1e-12?1e-12:d); }
// hem and seams: the edge rounds off, behind it lies fine stitching. Return value = darkening in the grooves
float hem(float border, float seam, inout vec3 n){
    float detail=clamp(1.9-distance(wp,camera_pos)*.35,0.,1.); vec3 g=slope(border,n); float l=length(g); if(l>1.5) g*=1.5/l;
    float round_toe=smoothstep(.0034,.0,border), groove=exp(-pow((border-.0052)/.0008,2.))*detail; float vz=sign(border-.0052);
    vec3 q=slope(seam,n); l=length(q); if(l>1.5) q*=1.5/l; float notch=exp(-pow(seam/.0009,2.))*detail*step(.004,border);
    n=normalize(n-g*round_toe*.75+g*vz*groove*.35+q*sign(seam)*notch*.35);
    return (1.-.38*groove)*(1.-.35*notch)*(1.-.30*smoothstep(.0012,.0,border));
}
// Folds (m): irregular compression folds at waist, groin, armpit, elbow, knee and ankle, plus soft tension folds everywhere
float fold(float s){ s=fract(s); return s<.68?smoothstep(0.,.68,s):1.-smoothstep(.68,1.,s); }      // gentle rise, steep fall
float creases(vec3 p, float looseness, float skirt){
    float a=abs(p.x), arm=smoothstep(.17,.21,a)*smoothstep(1.02,1.06,p.z), g=noise(p*vec3(11.,11.,15.)+3.), g2=noise(p*vec3(26.,26.,9.)), f=noise(p*vec3(34.,34.,26.)+7.), da=smoothstep(.30,.66,g2);
    float t=exp(-pow((p.z-1.10)/.045,2.))*(1.-arm), l=(1.-skirt)*exp(-pow((p.z-(.835+.95*a))/.030,2.))*smoothstep(.02,.08,a)*(1.-arm)*step(p.z,1.02), k=(1.-skirt)*exp(-pow((p.z-.505)/.045,2.)), u=(1.-skirt)*exp(-pow((p.z-.25)/.040,2.));
    float e=arm*exp(-pow((a-.325)/.05,2.)), c=(1.-arm)*exp(-pow(distance(vec3(a,p.y,p.z),vec3(.150,.10,1.29))/.05,2.));
    float h=.0021*(g-.5)*2.+.0006*(f-.5);
    h+=da*(.0010*t*fold(p.z*31.+2.6*g+p.x*2.)+.0014*l*fold((p.z-.80*a)*27.+2.4*g+.7*f)+.0017*k*fold(p.z*24.+p.x*4.+3.*g)+.0021*u*fold(p.z*33.+3.*g+p.x*8.));
    h+=da*(.0021*e*fold((a*.68-p.z*.73)*27.+3.*g)+.0013*c*fold((a+p.z*.6)*28.+2.*g));
    return h*looseness;
}
// Where on a net? x = around the leg (0..1), y = along leg and foot (m). At the ankle the coordinates fan out around a point in front of the instep,
// foot_bend = that point (y,z), how far the foot is stretched (radians) and the distance of its middle: so the meshes run evenly from thigh to toe
uniform vec4 foot_bend;
vec2 net_uv(vec3 p){
    p.x=abs(p.x); float z=clamp((p.z-.20)/.08,0.,7.), xc=z<2.?mix(.170,.155,z*.5):z<4.?mix(.155,.129,z*.5-1.):mix(.129,.104,(z-4.)/3.), yc=z<3.?mix(.083,.093,z/3.):mix(.093,.120,min(z-3.,1.));
    vec2 q=foot_bend.xy-p.yz; if(q.y<=0.) return vec2(atan(p.x-xc,yc-p.y)/6.2832,p.z);
    float phi=min(atan(q.y,q.x),foot_bend.z), t=0., h=length(q), m=mix(foot_bend.x-.083,foot_bend.w,phi/foot_bend.z);
    if(phi>=foot_bend.z){ vec2 r=vec2(cos(phi),sin(phi)); h=dot(q,r); t=max(dot(q,vec2(-r.y,r.x)),0.); m+=foot_bend.z<1.?-.2*t:.12*t; }
    return vec2(atan(p.x-mix(.170,.176,phi/foot_bend.z),h-m)/6.2832,foot_bend.y-.125*phi-t); }
float yarn=0.; float density=1.; float calmness=1.;      // density: how much fishnet and nylon cover; the rest really is see-through
// where on the fabric? wrapped around the body; on leg and foot the plane the surface faces most: so patterns have the same size everywhere
bool shoe_uv=false;
vec2 wrap(){
    if(!shoe_uv) return vec2(atan(rest_pos.x,rest_pos.y-.09)*.135,rest_pos.z);
    vec3 a=abs(rest_normal)*vec3(1.,1.,.9); return a.z>max(a.x,a.y)?rest_pos.xy:a.x>a.y?rest_pos.yz:rest_pos.xz; }
vec4 fabric_tex(vec4 g, vec3 n, vec3 v, float folds){
    vec2 planar=wrap();
    vec3 c=vec3(0), glow_plus=vec3(0); vec4 m=vec4(0); float emission=0.;
    for(int i=0;i<4;i++){ c+=color[i].rgb*g[i]; m+=kind[i]*g[i]; emission+=color[i].a*g[i]; }
    float near=clamp(2.2-distance(wp,camera_pos)*.45,0.,1.);
    int kind_nr=g.x>=max(g.y,max(g.z,g.w))?0:g.y>=max(g.z,g.w)?1:g.z>=g.w?2:3; float pattern=kind[kind_nr].w, foot=length(fwidth(rest_pos));      // foot = size of a pixel on the fabric
    if(m.w<0.) m.w=0.; m.w*=calmness;
    if(pattern<-10.5){                                                               // holographic snake: black scales with patches of shimmering foil
        vec2 q=vec2(planar.x/.0040+planar.y/.0052,planar.x/.0040-planar.y/.0052)*.5+40., f=fract(q)-.5; float k=1.-smoothstep(.25,.75,foot/.0040), edge=max(abs(f.x),abs(f.y)), z1=fract(sin(dot(floor(q),vec2(127.1,311.7)))*43758.5);
        float folie=smoothstep(.50,.60,noise(rest_pos*vec3(48.,48.,34.)))*(1.-.7*k*step(.72,z1)); vec3 scale_color=.5+.5*cos(6.283*(noise(rest_pos*26.+4.)*1.6+.9*dot(n,v))+vec3(0.,2.1,4.2));
        c=mix(c*.6,mix(vec3(.62),scale_color,.55)*.80,folie*(1.-.75*k*smoothstep(.36,.46,edge))); n=normalize(n+k*.14*vec3(f.x-f.y,0.,f.x+f.y)); m.w=0.; m.y=.55*folie; pattern=0.; }
    else if(pattern<-9.5){                                                                // leopard: brown spots, each surrounded by a broken black ring. Computed in 3D, hence without a seam
        vec3 q=rest_pos/.0215+vec3(20.)+.35*vec3(noise(rest_pos*90.),noise(rest_pos*90.+5.),noise(rest_pos*90.+11.)), id=floor(q), f=fract(q), near_=vec3(0); float d1=9., d2=9., zz=0.;
        for(int i=0;i<27;i++){ vec3 o=vec3(i%3-1,(i/3)%3-1,i/9-1), z=fract(sin(vec3(dot(id+o,vec3(127.1,311.7,74.7)),dot(id+o,vec3(269.5,183.3,246.1)),dot(id+o,vec3(113.5,271.9,124.6))))*43758.5), e=o+.15+.7*z-f; float l=length(e);
            if(l<d1){ d2=d1; d1=l; near_=e; zz=z.x; } else d2=min(d2,l); }
        float w=max(foot/.0215,.03), t=d2-d1, break_=noise(q*3.1+zz*40.), gap=.13+.10*noise(q*2.3+7.), wide=.17+.16*break_;      // t: distance to the border between two spots
        float inside=smoothstep(gap-w,gap+w,t), core=smoothstep(gap+wide-w,gap+wide+w,t)*step(.22,zz), ring=inside*(1.-core)*smoothstep(.27,.34,break_);
        c*=.72+.60*noise(rest_pos*vec3(35.,35.,18.)); c=mix(c,c*vec3(.46,.34,.28),core); c=mix(c,vec3(.010,.007,.006),ring); m.w=0.; pattern=0.; }
    else if(pattern<-8.5){                                                                // snake skin: diamonds made of dark scales, every scale is coloured completely or not at all
        vec2 q=vec2(planar.x/.0058+planar.y/.0074,planar.x/.0058-planar.y/.0074)*.5+40., id=floor(q), f=fract(q)-.5; float z1=fract(sin(dot(id,vec2(127.1,311.7)))*43758.5), z2=fract(z1*57.3), k=1.-smoothstep(.25,.75,foot/.0056);
        vec2 p=uv.y<.235?planar/vec2(.058,.074)+.5:vec2(uv.x*6.,uv.y/.088); p+=.10*vec2(noise(rest_pos*70.)-.5,noise(rest_pos*70.+9.)-.5); p.x+=.5*mod(floor(p.y),2.); vec2 e=abs(fract(p)-.5); float d=e.x+e.y;            // d: 0 in the middle of the diamond, .5 at its edge
        float dark_level=smoothstep(.27,.33,d)*(1.-smoothstep(.47,.54,d))+.75*(1.-smoothstep(.05,.11,d))+.42*smoothstep(.60,.72,d), medium=1.-smoothstep(.26,.36,d);
        float s=clamp(mix(dark_level,step(z1*.85+.08,dark_level),.80*k),0.,1.); vec3 bright=c*mix(1.,.50,medium)*(.80+.35*z2*k); c=mix(bright,c*.035+.006,s);
        float edge=max(abs(f.x),abs(f.y)); c*=1.-.62*k*smoothstep(.36,.47,edge); n=normalize(n+k*.16*vec3(f.x-f.y,0.,f.x+f.y)); m.w=0.; pattern=0.; }
    if(pattern<-6.5) pattern=0.;
    float skirt=folds<-.5||folds>1.5?1.:0.;
    if(folds>1.5){                                                                 // ruching: soft, irregular cross folds that start at the side seams
        float a=abs(rest_pos.x), g=noise(rest_pos*vec3(9.,9.,11.)), g2=noise(rest_pos*vec3(13.,13.,22.)+5.), k=1.-smoothstep(.003,.010,foot);
        float h=.0022*smoothstep(.35,.7,g2)*(.12+.88*smoothstep(.03,.13,a))*fold((rest_pos.z+.16*a)*24.+1.1*g)+.0016*(g-.5); n=normalize(n-k*slope(h,n)); c*=1.+k*clamp(h*30.-.04,-.10,.05); folds=0.; }
    if(pattern<-.5 && pattern>-1.5){                                                  // ribbed fabric: fine lengthwise ribs
        float h=planar.x/.0062, k=1.-smoothstep(.15,.5,foot/.0062); float s=sin(h*6.2832);
        n=normalize(n+.55*k*s*normalize(cross(n,vec3(0,0,1))+vec3(1e-4))); c*=1.-.30*k*(.5+.5*cos(h*6.2832)); }
    else if(pattern<-1.5 && pattern>-2.5){                                            // jeans: diagonal twill, washed out on thighs and seat
        float k=1.-smoothstep(.2,.6,foot/.0022), s=sin((rest_pos.x+rest_pos.y+rest_pos.z*.8)*2856.); float w=noise(rest_pos*vec3(9.,9.,6.))*.6+noise(rest_pos*vec3(60.,60.,24.))*.4;
        c*=.62+.75*w; c+=vec3(.11,.13,.15)*smoothstep(.03,.10,dot(c,vec3(.4)))*smoothstep(.55,.95,n.y*sign(n.y))*smoothstep(.45,.62,rest_pos.z)*smoothstep(.92,.80,rest_pos.z)*(.5+w); c*=1.-.28*k*(.5+.5*s); c+=.020*k*pow(.5-.5*s,3.);
    }
    else if(pattern<-5.5){                                                           // sequins: overlapping discs in rows, each tilted a little differently
        vec2 q=planar/vec2(.0062,.0050); float r0=floor(q.y); q.x+=.5*mod(r0,2.); vec2 id=vec2(floor(q.x),r0), f=fract(q)-vec2(.5,.62); float k=1.-smoothstep(.25,.75,foot/.0058), l=length(f*vec2(1.,.86));
        float z1=fract(sin(dot(id,vec2(127.1,311.7)))*43758.5), z2=fract(z1*57.3); vec3 m2=normalize(n+mix(.05,.20,k)*vec3(z1-.5,z2-.5,fract(z2*91.7)-.2)+k*.25*vec3(0,0,f.y));
        vec3 r1=reflect(-v,m2), sp=env_light(r1,.6)*1.5; vec3 h1=normalize(vec3(-3.18-wp.x,0.,3.18-wp.z)), h2=normalize(vec3(3.18-wp.x,0.,3.18-wp.z)), h3=normalize(camera_pos+vec3(-1.2,0.,.9)-wp);
        float gl=pow(max(dot(r1,h1),0.),42.)+pow(max(dot(r1,h2),0.),42.)+pow(max(dot(r1,h3),0.),42.)*(.8+studio);
        glow_plus=(c*2.2+.05)*sp+(c*3.+.35)*gl*.9; glow_plus*=1.-.75*k*smoothstep(.40,.52,l); c*=.55*(1.-.6*k*smoothstep(.40,.52,l)); }
    else if(pattern<-4.5){                                                           // plaid: base colour, violet bands, light lines lengthwise and crosswise
        vec2 q=abs(rest_pos.x)>.185&&rest_pos.z>.99?vec2(abs(rest_pos.x)*.68+rest_pos.z*.73,abs(rest_pos.x)*.73-rest_pos.z*.68):planar; q/=.046; vec2 f=abs(fract(q)-.5), w=max(fwidth(q),1e-4);
        vec2 wide=1.-smoothstep(.13-w,.13+w,abs(f-.30)), bright=1.-smoothstep(.020-w*.7,.020+w*.7,f), detail2=1.-smoothstep(.010-w*.7,.010+w*.7,abs(f-.44)); bright=clamp(bright+.6*detail2,0.,1.)*clamp(.10/max(w,vec2(.02)),0.,1.);
        vec3 viol=c*vec3(3.2,1.3,1.5)+vec3(.012,0.,.012), white_=vec3(.62,.62,.68);
        c=mix(c,viol,.55*wide.x); c=mix(c,viol*.8,.45*wide.y); c=mix(c,white_,.60*bright.x); c=mix(c,white_,.60*bright.y); }
    else if(pattern<-3.5){                                                           // rhinestones: staggered rows of cut stones on fabric
        vec2 q=planar/.0072; q.x+=.5*mod(floor(q.y),2.); vec2 id=floor(q), f=fract(q)-.5; float l=length(f), k=1.-smoothstep(.25,.7,foot/.0072), st=smoothstep(.40,.34,l);
        float z1=fract(sin(dot(id,vec2(127.1,311.7)))*43758.5), z2=fract(z1*57.3), border=floor((atan(f.y,f.x)+3.1416)/.7854), zu=fract(sin(dot(vec3(id,border),vec3(12.9,78.2,37.7)))*43758.5);
        vec3 r1=reflect(-v,normalize(n+.55*vec3(zu-.5,z1-.5,z2-.5))); float flash=pow(max(.5+.5*sin(dot(r1,vec3(9.,11.,13.))*2.5+z1*40.),0.),7.);
        vec3 shimmer=.75+.35*cos(6.283*(z2+dot(r1,vec3(.4)))+vec3(0.,2.1,4.2));
        c*=1.-.55*k*smoothstep(.12,.0,abs(l-.40)); c=mix(c,shimmer*(.22+.45*zu),k*st); glow_plus=k*st*flash*(.9*shimmer+.4); }
    else if(pattern<-2.5){                                                           // lace: opaque, with a lighter flower pattern
        vec2 q=(shoe_uv?planar:rest_pos.xz)/.0085; q.x+=.5*mod(floor(q.y),2.); vec2 f=fract(q)-.5; float w=atan(f.y,f.x), l=length(f), k=1.-smoothstep(.2,.6,foot/.0085);
        vec3 ground_y=kind_nr==0?c*2.4+.030:color[0].rgb*.85+.012;
        c=mix(c,ground_y,.85*mix(.22,1.-smoothstep(.0,.07,abs(l-.31-.09*cos(w*5.))),k)); }
    if(folds>.01){                                                                 // ruched centre of the chest: folds fan outwards from the bridge
        float s=(rest_pos.z-1.225)/(.020+.75*abs(rest_pos.x)), h=folds*.0030*fold(s*2.6+.7*noise(rest_pos*vec3(30.,30.,30.))+(rest_pos.x>0.?.37:0.)); n=normalize(n-slope(h,n)); c*=1.+clamp((h-.0014*folds)*170.,-.35,.08); }
    if(m.w>.01){ vec3 q=rest_pos*420.; float a=noise(q); n=normalize(n+m.w*near*.30*(vec3(noise(q+vec3(.6,0,0)),noise(q+vec3(0,.6,0)),noise(q+vec3(0,0,.6)))-a)); }
    float silky=pattern<-.5?0.:(1.-smoothstep(.0,.1,abs(m.x-.42)))*(1.-smoothstep(.1,.3,m.z));     // silk: the gloss spreads out widely across the thread
    float textile=(1.-m.y)*(1.-smoothstep(.1,.7,m.z))*smoothstep(.10,.45,m.x);        // matte, fabric, silk: woven; patent, leather and metal are not
    if(textile>.01){
        float looseness=pattern<-4.5&&pattern>-5.5?2.3:pattern<-1.5&&pattern>-2.5?1.7:pattern<-3.5?.25:.62;     // shirt and jeans crease more than swimwear
        float h=creases(rest_pos,looseness,skirt); n=normalize(n-textile*(1.-smoothstep(.0025,.008,foot))*slope(h,n)); c*=1.+clamp((h-.0006*looseness)*130./max(looseness,.6),-.30,.10)*textile;
        c*=.93+.14*noise(rest_pos*vec3(230.,230.,90.))*near+.07*(1.-near);                  // yarn is never perfectly even
        float web=(1.-smoothstep(.12,.35,foot*570.))*textile*(pattern<0.?0.:1.); n=normalize(n+web*.10*vec3(sin(rest_pos.x*3600.),sin(rest_pos.y*3600.),sin(rest_pos.z*3600.)));
        c*=1.-.16*web*(.5+.5*sin(rest_pos.z*3600.)*sin((rest_pos.x+rest_pos.y)*3600.)); }
    float leather=smoothstep(.15,.3,m.z)*(1.-smoothstep(.5,.8,m.z))*(1.-m.y);         // leather: fine creases, dull and polished areas
    if(leather>.01){ float h=creases(rest_pos,.8,skirt); n=normalize(n-leather*(shoe_uv?.12:1.)*(1.-smoothstep(.0025,.008,foot))*slope(h,n)); m.x+=leather*.22*(noise(rest_pos*vec3(22.,22.,16.))-.5); c*=1.+leather*.5*(noise(rest_pos*vec3(40.,40.,30.))-.5); }
    if(yarn>0.){ m.x=max(m.x,.72); m.y*=.25; m.z=0.; silky=0.; textile=max(textile,.6); }          // nets and nylon are yarn: dull, never a mirror like latex
    vec3 F0=mix(vec3(.04),c,m.y), r=reflect(-v,n); float f=pow(1.-max(dot(n,v),0.),5.), roughness=m.x;
    float ao=mix(.35,1.,occlusion(wp,n,1.3))*mix(.72,1.,smoothstep(-.9,.5,n.z)), wo=mix(.45,1.,occlusion(wp,r,1.3));
    vec3 e=diffuse(wp,n), a=c*(1.-m.y)*e*ao; a+=(c*.55+.045)*e*ao*textile*pow(1.-max(dot(n,v),0.),2.6);          // fibre fuzz at the edge
    a+=env_light(r,1.+roughness*5.5)*(F0*(1.+2.2*m.y)+(1.-F0)*f*(1.-roughness*.7)*.6)*wo*(1.-.6*textile*smoothstep(.04,.10,m.w))*(1.-.7*yarn);
    a+=(env_light(r,2.6)*(.04+.55*f)+env_light(r,4.6)*.06)*m.z*wo;                                // clear coat
    // highlights of the two ceiling strips and the camera
    float hard=mix(260.,6.,sqrt(roughness)), st=mix(1.,.10,roughness)*(1.-.8*yarn); vec3 l1=normalize(vec3(-3.18-wp.x,0.,3.18-wp.z)), l2=normalize(vec3(3.18-wp.x,0.,3.18-wp.z)), l3=normalize(camera_pos+vec3(-1.2,0.,.9)-wp);
    vec3 gl=vec3(.42,.74,1.)*(pow(max(dot(r,l1),0.),hard)+pow(max(dot(r,l2),0.),hard))+vec3(.8,.9,1.)*pow(max(dot(r,l3),0.),hard)*(.8+studio);
    a+=gl*st*(F0*6.+m.z*.5)*wo*(pattern<-1.5&&pattern>-2.5?.25:1.-.75*textile*smoothstep(.04,.10,m.w));      // jeans and fabric are dull
    if(silky>.01){ vec3 t=normalize(cross(n,vec3(1,0,0))+vec3(0,0,1e-3)); float s1=dot(t,normalize(l1+v)), s2=dot(t,normalize(l2+v)), s3=dot(t,normalize(l3+v)); a+=silky*(c*1.4+.03)*ao*(vec3(.42,.74,1.)*(pow(max(1.-s1*s1,0.),24.)*max(dot(n,l1),0.)+pow(max(1.-s2*s2,0.),24.)*max(dot(n,l2),0.))+.8*pow(max(1.-s3*s3,0.),24.)*max(dot(n,l3),0.)); }
    return vec4(a+c*emission*1.6+glow_plus,1.);
}
void main(){
    vec3 n=normalize(IS_FRONT?wn:-wn), v=normalize(camera_pos-wp), c; vec4 zone=vec4(0); float alpha=1., gloss=.04, lod=5.;
    for(int i=0;i<4;i++) if(around_eye[i].w>0. && distance(camera_pos,around_eye[i].xyz)<around_eye[i].w+.06 && distance(wp,around_eye[i].xyz)<around_eye[i].w*1.10+.02) discard;      // seen from inside the ball: whatever is dented into it is behind its skin, single fingers do not poke through
    if(pov>.5 && ((fabric>=4 && fabric<=7) || rest_pos.z>1.44)) discard;      // her own eyes: the head can only be seen in the mirror image
    if(pov>.5 && !IS_FRONT){                            // never look into her own body: insides close to the eye are left out, the others are plain skin
        if(fabric!=3 && distance(wp,camera_pos)<.12) discard;
        if(fabric==1) n=vec3(0,0,1);
    }
    if(fabric==8 && rest_pos.z<boot_to && abs(rest_pos.x)<.30) discard;      // the trousers end inside the boot shaft
    if(fabric==8){                                   // outfit shell: the cut is stored at the mesh points
        float edge=max(fwidth(cut.x),1e-5), deck=clamp(cut.x/edge+.5,0.,1.); if(deck<.06) discard;      // soft edge via antialiasing
        vec3 w=max(fwidth(cut.xyz),1e-5), a=smoothstep(-w*.7,w*.7,cut.xyz);
        zone=vec4((1.-a.y)*(1.-a.z),a.y*(1.-a.z),a.z,0.); if(cut.w<0.) zone=vec4(0,0,0,1);
        bool denim=kind[1].w<-1.5&&kind[1].w>-2.5&&cut.y>0.&&rest_pos.z<1.01; if(denim) zone=vec4(0,1,0,0);      // jeans: seams are a groove and stitching, not a coloured area
        float groove=hem(max(cut.x,0.), abs(cut.y)<abs(cut.z)?cut.y:cut.z, n);
        frag_color=fabric_tex(zone,n,v,cut.w<.99&&cut.w>.97||cut.w>3.5?-1.:clamp(cut.w-1.,0.,2.)); frag_color.rgb*=groove; if(cut.w>3.5) frag_color.rgb*=mix(.30,1.06,clamp((cut.y-.02)/.02,0.,1.));      // ruched skirt: shadows in the valleys
        if(denim){ float f=1.-smoothstep(.0008,.0026,length(fwidth(rest_pos))), q=rest_pos.z*1.3+rest_pos.x*.8+rest_pos.y*.6, stroke=smoothstep(.22,.30,abs(fract(q/.0046)-.5)+.12);
            float thread=(1.-smoothstep(.0003,.0007,abs(cut.z+.0022)))+(1.-smoothstep(.0003,.0007,abs(cut.z+.0052)));
            frag_color.rgb*=1.-.45*mix(.4,1.,f)*smoothstep(-.0012,.0006,cut.z); frag_color.rgb=mix(frag_color.rgb,vec3(.40,.38,.36)*diffuse(wp,n),clamp(thread,0.,1.)*stroke*f*.85); }
        if(!IS_FRONT) frag_color.rgb*=.35;
        if(sheer>.005){                              // sheer side panels: fine mesh, denser when seen at an angle
            float side=a.y*(1.-a.z), opacity=mix(1.,.16,sheer); opacity=mix(opacity,1.,.55*pow(1.-abs(dot(n,v)),2.5)); float grain=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
            deck*=mix(1.,clamp(opacity+(grain-.5)*.25*step(.01,1.-opacity),0.,1.),side); if(deck<.06) discard; }
        frag_color.rgb*=1.-.72*notch; frag_color=vec4(fog(frag_color.rgb,wp),deck); return;
    }
    if(fabric==1 && rest_pos.z<stocking_to && abs(rest_pos.x)<.30) discard;
    if(fabric==1 && mask>.5 && cut.x>.010 && rest_pos.z>boot_to) discard;   // skin below the fabric
    if(fabric==0 || fabric==2){ vec3 z=vec3(0,1,0); if(fabric==0) suit(z); n=normalize(n+.03*vec3(sin(rest_pos.z*2600.),0,sin(rest_pos.x*2600.)));
        frag_color=fabric_tex(vec4(z,0.),n,v,0.); frag_color.rgb=fog(frag_color.rgb,wp); return; }
    if(fabric==3 || fabric==9){                       // shoes (zone stored at the point) and stockings (cut like clothing)
        if(rest_pos.z>shaft_to || fabric==9 && (cut.x<0. || cut.w<0.)) discard;
        int z=fabric==9?(cut.y<0.?1:0):int(cut.x+.5); if(fabric==3 && z==0 && cut.w>.5) z=1;      // lining like the heel
        shoe_uv=true; vec4 g=vec4(z==0,z==1,z==2,z==3); float mu=kind[z].w; calmness=mu>2.?.8:.10; float foot=length(fwidth(rest_pos)), groove=1.;
        if(z<2 && !(fabric==3 && z==1)) groove=hem(fabric==9?max(cut.x,0.):max(cut.y,0.),fabric==9?cut.y:cut.z,n);
        if(mu<-6.5 && mu>-8.5){
            if(!IS_FRONT) discard;      // one layer of net is enough: no second one shining through from behind
            float slant=1.-max(dot(n,v),0.);
            yarn=1.; vec3 across=normalize(cross(n,vec3(0,0,1))+vec3(1e-4));
            if(mu<-7.5){ vec2 q=net_uv(rest_pos)*vec2(260.,520.); float k=1.-smoothstep(.2,.6,foot*1000.), rib=.5+.5*cos(q.x*6.2832), loop=.5+.5*cos(q.y*6.2832+3.14*floor(q.x));      // nylon: fine knitted ribs, darker towards the edge of the leg
                density=mix(.36,.97,pow(slant,1.25))*(1.-.42*k*(1.-rib))*(1.-.18*k*loop)*smoothstep(.06,.34,1.-slant); n=normalize(n+.35*k*sin(q.x*6.2832)*across); }
            else { float count=fabric==9?24.:34.; vec2 q=net_uv(rest_pos); q*=vec2(count,count/.27); vec2 a=abs(fract(vec2(q.x+q.y,q.x-q.y))-.5); float w=max(max(foot*count/.27,.02),0.), d=.5-max(a.x,a.y);
                density=mix(1.-smoothstep(.115-w*.7,.115+w*.7,d),.36,smoothstep(.45,1.,w)); vec2 s=fract(vec2(q.x+q.y,q.x-q.y))-.5; float side=a.x>a.y?sign(s.x)*(a.x-.5):-sign(s.y)*(a.y-.5); n=normalize(n+across*side*7.*(1.-smoothstep(.1,.4,w))); }      // round threads
            density=max(density,1.-smoothstep(.0008,.0022,fabric==9?cut.x:cut.y)); if(fabric==9) density=1.-pow(max(1.-density,1e-3),clamp(cut.w/.003,0.,1.)); if(density<.02) discard;      // firm edge; foot and leg part fade into each other
        }
        frag_color=fabric_tex(g,n,v,0.); frag_color.rgb*=groove; if(!IS_FRONT) frag_color.rgb*=.4; frag_color=vec4(fog(frag_color.rgb,wp),density); return; }
    else { vec4 t=texture(image,uv); if(fabric==1 && pressure>0.) t.rgb=mix(t.rgb,textureLod(image,uv,6.).rgb,pressure);      // blur the compressed highlights of the skin texture
        c=pow(t.rgb,vec3(2.2)); alpha=t.a; }
    if(fabric==1){ c*=vec3(1.,.90,.83)*skin_tone.rgb; lod=5.; c*=1.-vec3(.34,.44,.46)*smoothstep(.026,.002,abs(rest_pos.x))*smoothstep(1.150,1.19,rest_pos.z)*smoothstep(1.315,1.26,rest_pos.z)*smoothstep(.15,.18,rest_pos.y); gloss=.028;
        if(mask>.5) c*=1.-vec3(.50,.58,.60)*smoothstep(-.013,.0,cut.x); }      // shadow of the fabric on the skin
    if(fabric==4){ lod=1.; gloss=.05; }
    if(fabric==6){ c=mix(c*vec3(.62,.50,.42),vec3(dot(c,vec3(.4,.4,.2)))*hair_tone.rgb*3.,hair_tone.a); lod=5.; gloss=.05; }
    if(fabric>=4 && alpha<(fabric==6?.35:.08)) discard;
    vec3 e=diffuse(wp,n); if(fabric==1) e=mix(e, diffuse(wp,normalize(n+v*.6))*vec3(1.1,.78,.68), .32);
    float ao=mix(.35,1.,occlusion(wp,n,1.3)); ao*=mix(.72,1.,smoothstep(-.9,.5,n.z));
    float fr=gloss+(1.-gloss)*pow(1.-max(dot(n,v),0.),5.)*(fabric==1?.35:.5);
    float under=fabric==1?smoothstep(net_to+.004,net_to-.012,rest_pos.z):0.;      // skin below a net: the yarn soaks up the gloss
    if(fabric==1){ fr*=(1.-.85*pressure)*(1.-.95*under); lod+=2.*pressure; }
    vec3 film=vec3(0);
    if(fabric==1 && oil>.005){                                                       // oil on the skin: an uneven, smooth film with reflections of its own
        float g=noise(rest_pos*vec3(38.,38.,30.)), g2=noise(rest_pos*vec3(210.,210.,170.)), o=oil*mix(.70+.45*g,1.,oil*.6), near=clamp(1.6-distance(wp,camera_pos)*.35,0.,1.); if(mask>.5) o*=smoothstep(.002,-.004,cut.x);
        vec3 m=normalize(n+(.030*(g-.5)+.010*near*(g2-.5))*vec3(1.,.6,-.8)), r=reflect(-v,m); float F=.035+.965*pow(1.-max(dot(m,v),0.),5.)*.55, hard=mix(9.,60.,o);
        vec3 L1=normalize(vec3(-.55,.35,.75)), L2=normalize(vec3(.6,-.3,.72)), L3=normalize(vec3(.1,.9,.45));
        vec3 gl=vec3(.62,.82,1.)*(pow(max(dot(r,L1),0.),hard)+.8*pow(max(dot(r,L2),0.),hard))+vec3(.8,.9,1.)*pow(max(dot(r,L3),0.),hard)*(.35+.5*studio);
        vec3 wide=vec3(.62,.82,1.)*(pow(max(dot(r,L1),0.),hard*.22)+.8*pow(max(dot(r,L2),0.),hard*.22))+vec3(.8,.9,1.)*pow(max(dot(r,L3),0.),hard*.22)*.4;
        film=((env_light(r,3.9)*.7+env_light(r,4.7)*.5)*F*1.9+gl*.26*o+wide*.085)*o*ao*(1.-.93*under); c*=1.-vec3(.12,.17,.20)*o*(1.-under); }
    c=c*e*ao+env_light(reflect(-v,n),lod)*fr*ao+film;
    if(fabric==1) c*=1.-vec3(.55,.66,.68)*notch; frag_color=vec4(fog(c,wp),alpha);
}'''

BALL_V = HEAD + '''
uniform mat4 p3d_ViewProjectionMatrix; uniform vec4 cones[96]; uniform int n_cones; uniform vec4 near_cones[6];      // n_cones: how many body parts are close to this ball, near_cones: which ones
uniform vec4 ball; uniform vec4 anchor; uniform vec4 extra; uniform vec4 plane[14]; uniform int n_planes; uniform vec3 player_pos;
in vec4 p3d_Vertex; out vec3 wp; out vec3 wn; out float tight; out vec3 direction_;
float body(vec3 p){
    float d=9.; p-=player_pos;
    for(int i=0;i<n_cones;i++){ int q=2*int(near_cones[i/4][i%4]+.5); vec3 a=cones[q].xyz, u=cones[q+1].xyz-a; float t=clamp(dot(p-a,u)/max(dot(u,u),1e-9),0.,1.);
        d=min(d, length(p-a-u*t)-mix(cones[q].w,cones[q+1].w,t)); }
    return d;
}
float smin(float a,float b,float k){ float h=max(k-abs(a-b),0.)/k; return min(a,b)-h*h*k*.25; }
float width_(vec3 d){
    float R=ball.w, z=extra.x, s=extra.y;
    // slightly uneven shape + wobble
    float r=R*(1.+.014*sin(dot(d,vec3(2.1,1.7,2.6))+s)+.008*sin(dot(d,vec3(-3.1,2.7,1.9))+s*2.)
              +extra.z*.13*sin(z*17.+dot(d,vec3(1.5,2.5,2.))*1.6));
    // sticky tip towards the anchor point
    vec3 q=anchor.xyz-ball.xyz; float l=length(q);
    if(anchor.w>0. && l>1e-4) r+=(min(max(l-R,0.),R*.2)+min(.02,R*.15))*pow(max(dot(d,q/l),0.),6.)*anchor.w;
    // small bulge where the ball sits on a wall or the floor
    if(extra.w>0. && l>1e-4){ float h=(r*dot(d,q/l)-l)/(R*.16); r+=R*.13*exp(-h*h); }
    float k=R*.16;
    for(int i=0;i<n_planes;i++){ float s2=dot(plane[i].xyz,d); if(s2>.01) r=smin(r, max(plane[i].w-dot(plane[i].xyz,ball.xyz),0.)/s2, k); }
    if(n_cones>0){ float t=0.; for(int i=0;i<18;i++){ float a=body(ball.xyz+d*t)-.004; t+=max(a,0.)*.97; if(a<.0015||t>r+k) break; } r=smin(r,t,k); }
    return max(r,.004);
}
void main(){
    vec3 d=normalize(p3d_Vertex.xyz), t1=normalize(cross(d,abs(d.z)<.9?vec3(0,0,1):vec3(1,0,0))), t2=cross(d,t1); float e=clamp(.018/ball.w,.02,.05);
    float r=width_(d); vec3 d1=normalize(d+t1*e), d2=normalize(d+t2*e), p=d*r;
    vec3 n=normalize(cross(d1*width_(d1)-p, d2*width_(d2)-p)); if(dot(n,d)<0.) n=-n;
    wp=ball.xyz+p; wn=n; direction_=d; tight=clamp(r/ball.w,0.,1.2); gl_Position=p3d_ViewProjectionMatrix*vec4(wp,1.);
}'''

STRAND_V = HEAD + '''
uniform mat4 p3d_ViewProjectionMatrix; uniform vec4 points[24]; in vec4 p3d_Vertex; out vec3 wp; out vec3 wn; out float tight; out vec3 direction_;
vec4 at(float t){ t=clamp(t,0.,23.); int i=min(int(t),22); float f=t-float(i); vec4 a=points[max(i-1,0)], b=points[i], c=points[i+1], d=points[min(i+2,23)];
    return .5*((2.*b)+(c-a)*f+(2.*a-5.*b+4.*c-d)*f*f+(3.*b-a-3.*c+d)*f*f*f); }
void main(){                                    // thread between twin balls: x = position along it, y = angle
    vec4 p=at(p3d_Vertex.x); vec3 u=normalize(at(p3d_Vertex.x+.2).xyz-at(p3d_Vertex.x-.2).xyz+vec3(0.,0.,1e-5)), a=normalize(cross(u,abs(u.z)<.9?vec3(0,0,1):vec3(1,0,0))), b=cross(u,a);
    wn=a*cos(p3d_Vertex.y)+b*sin(p3d_Vertex.y); direction_=wn; tight=1.; wp=p.xyz+wn*p.w; gl_Position=p3d_ViewProjectionMatrix*vec4(wp,1.);
}'''

GOO_F = HEAD + LIGHTING + '''
uniform vec4 blob_a, blob_b, blob_c, blob_d;      // colour+metal | second colour+glow | gloss, roughness, transparency, iridescence | pattern, fineness
uniform vec4 special;      // special balls: kind (1 late fuse, 2 mother ball, 3 decoy), strength, hardness
uniform float cold; uniform vec2 field; uniform float opacity;                              // below 1: giant ball in front of the camera, finely dithered transparency
in vec3 wp; in vec3 wn; in float tight; in vec3 direction_; out vec4 frag_color;
vec3 scatter(vec3 p){ p=fract(p*vec3(.1031,.1030,.0973)); p+=dot(p,p.yxz+33.33); return fract((p.xxy+p.yxx)*p.zyx); }
float line(float x, float b){ float f=fwidth(x)+1e-4, a=abs(fract(x)-.5); return smoothstep(.5-b-f,.5-b+f,a); }
float pattern(vec3 d){
    int kind=int(blob_d.x+.5); float g=blob_d.y;
    if(kind==1) return line(d.z*g*.8+.5,.07);
    if(kind==4) return line(d.x*g*.6+.45*sin(d.y*g*.9+1.3*sin(d.z*g*.7))+.25*sin(d.z*g*1.3),.08);
    vec3 p=d*g*.8+17., c=floor(p), f=p-c; float a=9., b=9.;
    for(int x=-1;x<=1;x++) for(int y=-1;y<=1;y++) for(int z=-1;z<=1;z++){ vec3 o=vec3(x,y,z), q=o+.15+.7*scatter(c+o)-f; float l=length(q); if(l<a){ b=a; a=l; } else b=min(b,l); }
    return kind==2 ? 1.-smoothstep(.05,.05+fwidth(b-a)*1.5+.02,b-a) : 1.-smoothstep(.30,.30+fwidth(a)*1.5+.01,a);
}
void main(){
    if(opacity<.995 && (!IS_FRONT || fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))>=opacity)) discard;
    vec3 n=normalize(IS_FRONT?wn:-wn), v=normalize(camera_pos-wp), r=reflect(-v,n);
    float nv=max(dot(n,v),0.), f=pow(1.-nv,5.), ao=mix(.25,1.,occlusion(wp,n,1.25)), wo=mix(.4,1.,occlusion(wp,r,1.25)), metal=blob_a.w, roughness=blob_c.y;
    float m=blob_d.x>.5?pattern(normalize(direction_)):0., deck=1.-blob_c.z*.93*(1.-.75*(1.-nv)*(1.-nv)); deck=max(deck,m*.85);
    roughness=mix(roughness,.95,special.z*.9);
    vec3 color=mix(blob_a.rgb,blob_b.rgb,m); color=mix(color,color*.6+vec3(.055,.062,.072),special.z); color=mix(color,vec3(.42,.68,.88),cold*.75);      // ice balls
    vec3 c=color*diffuse(wp,n)*ao*(1.-metal);
    vec3 g=env_light(r,roughness*6.)*(mix(.045,.85,metal)+.75*f*(1.-metal))*wo + env_light(r,min(7.,roughness*6.+3.))*(.05+.2*f)*ao;      // smooth clear coat + matte rubber
    g*=mix(vec3(1.),color*1.3+.02,metal)*blob_c.x*2.*(1.-.62*special.z);
    if(blob_c.w>0.){ vec3 film=.5+.5*cos(6.2832*(nv*1.5+.35*direction_.z+vec3(0.,.33,.67))); g=g*mix(vec3(1.),film*2.2,blob_c.w)+film*blob_c.w*(.03+.22*(1.-nv)*(1.-nv))*ao; }
    g+=lamp_gloss(wp,r,90.)*2.*wo*(1.-special.z);
    if(special.x>.5){
        vec3 d=normalize(direction_); float edge=pow(1.-nv,2.);
        if(special.x<1.5) g+=vec3(1.,.035,.02)*special.y*(.35+2.6*edge+1.3*special.y);      // late fuse: glows red, faster and faster
        else if(special.x<2.5){ float a=9.; for(int i=0;i<7;i++){ float w=float(i)*2.3999; float h=1.-2.*(float(i)+.5)/7.; vec3 o=vec3(cos(w)*sqrt(1.-h*h),sin(w)*sqrt(1.-h*h),h); a=min(a,length(d-o)); }
            g+=vec3(.10,.42,.95)*(.75*smoothstep(.44,.40,a)*smoothstep(.30,.42,a)+.10*smoothstep(.42,.0,a)); }      // mother ball: the small ones show through
        else g+=vec3(.55,.85,1.)*special.y*(.10+.95*edge);      // decoy: a faint inviting light
    }
    g+=blob_b.rgb*blob_b.w*4.*(blob_d.x>.5?m:.10+.9*pow(1.-nv,2.5));
    if(field.x>.01){                                 // magnetic balls: blue field lines run from pole to pole, bright while the ball is pulling
        vec3 d=normalize(direction_); float w=atan(d.y,d.x)*1.2732, l=line(w+.5,.035)*smoothstep(.985,.90,abs(d.z)), wave=pow(.5+.5*cos(d.z*7.-field.y*5.),3.), pol=smoothstep(.93,.95,abs(d.z))*(1.-smoothstep(.975,.985,abs(d.z)));
        g+=vec3(.10,.50,1.)*(l*(.25+1.5*wave)+pol*1.1)*(.35+2.2*field.x*field.x); }
    frag_color=deck>.999?vec4(fog(c+g,wp),1.):vec4(fog(c,wp)*deck+fog(g,wp)-fog(vec3(0.),wp),deck);
}'''

ROOM_V = (
    HEAD
    + '''
uniform mat4 p3d_ViewProjectionMatrix; uniform mat4 p3d_ModelMatrix; in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec2 p3d_MultiTexCoord0; in vec4 p3d_Color;
out vec3 wp; out vec3 wn; out vec2 uv; flat out int kind;
void main(){ vec4 p=p3d_ModelMatrix*p3d_Vertex; wp=p.xyz; wn=p3d_Normal; uv=p3d_MultiTexCoord0; kind=int(p3d_Color.r*255.+.5); gl_Position=p3d_ViewProjectionMatrix*p; }'''
)

ROOM_F = HEAD + LIGHTING + '''
uniform sampler2D wall0; uniform sampler2D wall1; uniform sampler2D wall2; uniform sampler2D wall3; uniform float wall_mirrors;
uniform vec4 hatch[6]; uniform int n_hatches; uniform vec4 glue[12]; uniform int n_glue; uniform vec4 slime[24]; uniform int n_slime; uniform vec4 blob_a, blob_b;
uniform sampler2D light; uniform sampler2D mirror; uniform vec2 size; uniform float glow; uniform float with_reflection; uniform vec4 away;
in vec3 wp; in vec3 wn; in vec2 uv; flat in int kind; out vec4 frag_color;
void main(){
    if(kind==2) for(int i=0;i<n_hatches;i++) if(all(lessThan(abs(wp.xy-hatch[i].xy),hatch[i].zw))) discard;      // open trapdoor
    vec3 n=normalize(IS_FRONT?wn:-wn), v=normalize(camera_pos-wp), l=texture(light,uv).rgb, c; l=l*l*6.*blackout+flashlight(wp,n)*1.6;
    if(kind==3) c=vec3(.42,.74,1.)*7.*blackout;
    else if(kind==4) c=vec3(1.,.05,.04)*glow*mix(.10,1.,blackout);
    else if(kind==9) c=vec3(.10,1.,.45)*glow;
    else {
        vec3 f = kind==0?vec3(.13,.17,.23):(kind==1?vec3(.05,.06,.08):(kind==2?vec3(.05,.06,.08):vec3(.01)));
        float ao=occlusion(wp,n,0.), fr=.04+.5*pow(1.-max(dot(n,v),0.),5.);
        c=f*l*ao*1.25;
        if(kind==2 && with_reflection>.5){
            vec2 s=gl_FragCoord.xy/size, px=vec2(.0030,.0055); vec3 m=vec3(0);
            for(int i=-1;i<=1;i++) for(int k=-1;k<=1;k++) m+=min(textureLod(mirror,s+vec2(i,k)*px,2.4).rgb,vec3(2.5));
            c+=m/9.*(.12+.70*pow(1.-max(dot(n,v),0.),3.))*mix(.5,1.,ao);
        } else c+=env_light(reflect(-v,n),4.)*fr*ao*(kind==1?.5:.35);
    }
    if(kind==0 && wall_mirrors>.5 && abs(n.z)<.3){      // mirror chamber: the wall panels are mirrors
        vec2 s=gl_FragCoord.xy/size; vec3 m=abs(n.x)>abs(n.y)?(wp.x<0.?texture(wall0,s).rgb:texture(wall1,s).rgb):(wp.y<0.?texture(wall2,s).rgb:texture(wall3,s).rgb);
        c=c*.10+min(m,vec3(6.))*vec3(.74,.82,.90);
    }
    if(wp.z<-.06 && kind!=4 && kind!=9) c*=exp(wp.z*2.2+.1);      // shaft below the trapdoor: dark towards the bottom
    if(kind==2 && away.z>.5){                         // chamber: only two calm rings around the centre
        float q=length(wp.xy), f=fwidth(q)+1e-4; c+=vec3(.10,.45,1.)*(smoothstep(.03+f,.03,abs(q-1.5))+.6*smoothstep(.02+f,.02,abs(q-3.)))*(.35+.12*sin(away.x*1.3))*mix(.3,1.,blackout)*(1.-away.w);
    } else if(kind==2){                                     // arrows on the floor always point in the running direction (+y), a wave runs forward
        float y=wp.y+abs(wp.x)*.85, k=floor(y/1.5), t=y-k*1.5, f=fwidth(y)+1e-4;
        float shape=smoothstep(0.,f,t-.0)*(1.-smoothstep(.20,.20+f,t))*(1.-smoothstep(.50,.50+fwidth(wp.x)+1e-4,abs(wp.x)));
        float wave=pow(.5+.5*cos((k-away.x*4.)*1.0472),4.); c+=vec3(.08,1.,.42)*shape*(.22+1.5*wave)*(1.+away.y*1.5)*mix(.35,1.,blackout);
    }
    if(kind==2 && n_glue>0){                       // glue trap: tough violet film with a thick rim, finger strands and little bubbles
        float s=0.; vec2 g=vec2(0.), p=wp.xy+.028*vec2(sin(wp.y*13.+sin(wp.x*9.)),sin(wp.x*12.+sin(wp.y*8.)));
        for(int i=0;i<n_glue;i++){ vec2 d=p-glue[i].xy; float r=max(glue[i].z,.02), q=length(d)/r; if(q<1.15){ float h=smoothstep(1.06,.90,q)*glue[i].w; if(h>s){ s=h; g=d/max(length(d),1e-3)*smoothstep(.70,.97,q)*(1.-smoothstep(1.0,1.06,q)); } } }
        if(s>.01){
            vec2 z=p*17., zi=floor(z), h=fract(sin(vec2(dot(zi,vec2(127.1,311.7)),dot(zi,vec2(269.5,183.3))))*43758.5), zf=z-zi-.3-.4*h; float rb=.10+.20*h.x*h.y, lb=length(zf), bl=smoothstep(rb,rb*.75,lb)*step(.45,h.y), ring=smoothstep(rb*.45,rb*.95,lb)*bl;
            float pull=sin(p.x*31.+3.*sin(p.y*11.))*sin(p.y*27.+3.*sin(p.x*9.)); vec3 m=normalize(vec3(g*1.1+zf*bl*1.6+vec2(pull)*.05,1.)), r=reflect(-v,m); float q=pow(1.-max(dot(m,v),0.),4.);
            vec3 f=mix(vec3(.17,.075,.30),vec3(.34,.20,.52),clamp(length(g)*.8+ring*.7+pull*.12,0.,1.)); c=mix(c,f*(diffuse(wp,m)*1.1+.10)+env_light(r,1.)*(.13+.8*q),s*.93);
        }
    }
    if(kind==2 && n_slime>0){                      // slime: spots merge, a glossy film with a raised rim
        float s=0., ice=0.; vec2 g=vec2(0.), p=wp.xy+.035*vec2(sin(wp.y*9.+sin(wp.x*5.)),sin(wp.x*8.+sin(wp.y*6.)));
        for(int i=0;i<n_slime;i++){ vec2 d=p-slime[i].xy; float r=max(slime[i].z,.02), q=dot(d,d)/(r*r); if(q<4.){ float e=exp(-q*1.8)*slime[i].w; if(e<0.) ice-=e; else { s+=e; g-=e*d/(r*r); } } }
        if(ice>.12){                                // ice: duller, bright frost at the edge, clear inside with fine cracks
            float e=smoothstep(.14,.30,ice), inside=smoothstep(.30,.75,ice); vec2 z=p*7., zi=floor(z), zf=z-zi; float d1=9., d2=9.;
            for(int x=-1;x<=1;x++) for(int y=-1;y<=1;y++){ vec2 o=vec2(x,y), h=fract(sin(vec2(dot(zi+o,vec2(127.1,311.7)),dot(zi+o,vec2(269.5,183.3))))*43758.5); float l=length(o+h-zf); if(l<d1){ d2=d1; d1=l; } else d2=min(d2,l); }
            float ripped=1.-smoothstep(.0,.05,d2-d1), border=pow(1.-max(dot(vec3(0,0,1),v),0.),3.); vec3 m=normalize(vec3((d1-.4)*.03,(d2-.6)*.03,1.));
            c=mix(c,vec3(.10,.20,.29)*(1.3-.6*inside)*diffuse(wp,m)+env_light(reflect(-v,m),mix(3.5,.6,inside))*(.14+.7*border)+vec3(.16,.26,.34)*ripped*.55,e*.85);
        }
        float a=smoothstep(.16,.24,s), edge=a*(1.-smoothstep(.24,.75,s));
        if(a>0.){ vec3 m=normalize(vec3(-g*.045*edge*3.,1.)), r=reflect(-v,m); float q=pow(1.-max(dot(m,v),0.),4.);
            c=mix(c,(blob_a.rgb*.8+.012)*diffuse(wp,m)+env_light(r,1.2)*(.16+.8*q)+blob_b.rgb*blob_b.w*.5,a*.88); }
    }
    frag_color=vec4(fog(c,wp),1.);
}'''

SEARCHLIGHT_V = (
    HEAD
    + '''
uniform mat4 p3d_ViewProjectionMatrix; uniform mat4 p3d_ModelMatrix; uniform vec4 to; uniform float is_cone; in vec4 p3d_Vertex;
out vec3 wp; out vec3 wn; out vec2 at;
void main(){ vec3 v=p3d_Vertex.xyz; at=v.xy; vec3 q=v;
    if(is_cone>.5){ at=vec2(v.z,0.); q=to.xyz*v.z+vec3(v.xy*mix(.07,to.w,v.z),0.); }      // from the lamp (0) to the floor (1)
    wn=vec3(v.xy,.2); vec4 p=p3d_ModelMatrix*vec4(q,1.); wp=p.xyz; gl_Position=p3d_ViewProjectionMatrix*p; }'''
)

SEARCHLIGHT_F = (
    HEAD
    + '''in vec3 wp; in vec3 wn; in vec2 at; out vec4 frag_color; uniform vec3 camera_pos; uniform vec3 tone; uniform float is_cone;
void main(){
    float a;
    if(is_cone>.5) a=.055*pow(abs(dot(normalize(wn),normalize(camera_pos-wp))),1.6)*mix(1.5,.55,at.x);
    else { float r=length(at); a=.16*smoothstep(1.06,.90,r)+.55*smoothstep(.05,.0,abs(r-.98)); }
    frag_color=vec4(tone*a*exp(-max(distance(wp,camera_pos)-6.,0.)*.03),1.);
}'''
)

DEVICE_V = (
    HEAD
    + '''
uniform mat4 p3d_ViewProjectionMatrix; uniform mat4 p3d_ModelMatrix; in vec4 p3d_Vertex; in vec3 p3d_Normal; in vec2 p3d_MultiTexCoord0; in vec4 p3d_Color;
out vec3 wp; out vec3 wn; out vec4 color; out float emission;
void main(){ vec4 p=p3d_ModelMatrix*p3d_Vertex; wp=p.xyz; wn=mat3(p3d_ModelMatrix)*p3d_Normal; color=vec4(p3d_Color.rgb*p3d_Color.rgb,p3d_Color.a*p3d_Color.a); emission=p3d_MultiTexCoord0.x; gl_Position=p3d_ViewProjectionMatrix*p; }'''
)

DEVICE_F = (
    HEAD
    + LIGHTING
    + '''in vec3 wp; in vec3 wn; in vec4 color; in float emission; out vec4 frag_color; uniform float glow; uniform float solid;
void main(){                                    // cannons, pistol, rope: painted and bare metal, light strips
    if(solid<.995 && fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))>=solid) discard;
    if(emission>0.){ frag_color=vec4(fog(color.rgb*emission*glow,wp),1.); return; }
    vec3 n=normalize(IS_FRONT?wn:-wn), v=normalize(camera_pos-wp), r=reflect(-v,n); float m=color.a, f=pow(1.-max(dot(n,v),0.),5.), ao=mix(.35,1.,occlusion(wp,n,1.25));
    vec3 F=mix(vec3(.04),color.rgb*2.6+.05,m), c=color.rgb*diffuse(wp,n)*(1.-.45*m)*ao;
    c+=env_light(r,mix(5.,2.4,m))*(F+(1.-F)*f*.7)*ao+env_light(r,1.)*F*m*.45*ao+lamp_gloss(wp,r,40.)*F*2.;
    frag_color=vec4(fog(c,wp),1.);
}'''
)

GATE_F = (
    HEAD + LIGHTING + '''in vec3 wp; in vec3 wn; in vec2 uv; flat in int kind; out vec4 frag_color; uniform float glow;
void main(){ frag_color=vec4(fog(vec3(.08,1.,.42)*glow,wp),1.); }'''
)

FULLSCREEN_V = (
    HEAD + '''uniform mat4 p3d_ModelViewProjectionMatrix; in vec4 p3d_Vertex; in vec2 p3d_MultiTexCoord0; out vec2 uv;
void main(){ gl_Position=p3d_ModelViewProjectionMatrix*p3d_Vertex; uv=p3d_MultiTexCoord0; }'''
)

BRIGHT_F = (
    HEAD + '''uniform sampler2D source; uniform vec2 step; uniform float threshold; in vec2 uv; out vec4 frag_color;
void main(){ vec3 s=vec3(0); float g=0.; for(int i=-6;i<=6;i++){ float w=exp(-float(i*i)/14.); vec3 c=texture(source,uv+step*float(i)).rgb;
    c=max(c-threshold,0.); s+=min(c,vec3(8.))*w; g+=w; } frag_color=vec4(s/g,1.); }'''
)

IMAGE_F = (
    HEAD + '''uniform sampler2D source; uniform sampler2D specular; uniform float red; uniform float alarm; in vec2 uv; out vec4 frag_color;
vec3 film(vec3 x){ return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.); }
void main(){ vec3 c=texture(source,uv).rgb+texture(specular,uv).rgb*.35; vec2 q=uv-.5; float r=dot(q,q);
    c*=1.-r*.55; c=pow(film(c*1.25),vec3(1./2.2)); c=mix(c,c*vec3(1.,.55,.5),red*smoothstep(.12,.5,r)); c=mix(c,vec3(.78,.03,.02)+c*vec3(.35,.05,.05),alarm*smoothstep(.02,.40,r));
    c+=(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5)-.5)/255.; frag_color=vec4(c,1.); }'''
)
