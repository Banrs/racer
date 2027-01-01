// Sparse 16 m pages, in world space. Each page contains a 34 x 34
// material field (one shared texel all around) and a 4 x 4 lookup of
// analytic marking segments. A junction never inherits a different
// boundary by crossing between two nearby section planes.
function groundPages({tiles, field, marks}) {
  const count=tiles.length/2;
  let x0=Infinity, x1=-Infinity, z0=Infinity, z1=-Infinity;
  for (let i=0;i<tiles.length;i+=2) {
    x0=Math.min(x0,tiles[i]); x1=Math.max(x1,tiles[i]);
    z0=Math.min(z0,tiles[i+1]); z1=Math.max(z1,tiles[i+1]);
  }
  const w=x1+1-x0,h=z1+1-z0;
  const page=new Uint32Array(w*h);
  for (let i=0;i<count;i++) page[tiles[i*2]-x0+w*(tiles[i*2+1]-z0)]=i+1;
  const cells=new Array(count*16);
  const list=[];
  let entries=0;
  if (marks.length%12) throw new Error('Incomplete paint strokes');
  for (let i=0;i<marks.length;i+=12) {
    const x=marks[i],z=marks[i+1],a=marks[i+2],b=marks[i+3];
    const rad=.5*marks[i+4],endRad=.5*marks[i+11],m0=marks[i+9],m1=marks[i+10];
    const len=Math.hypot(a-x,b-z);
    if (len<.0005) continue;
    // A cubic's excursion from its chord is at most
    // t*(1-t)*length*max(|slope|), including at a cell boundary.
    const pad=Math.max(rad,endRad)+.52+.25*len*Math.max(Math.abs(m0),Math.abs(m1));
    const line=list.length;
    // A solid stroke can taper. Use the gap slot for its end radius
    // so every GPU segment still occupies three vec4s.
    const dash=marks[i+7];
    list.push(x,z,(a-x)/len,(b-z)/len,len,rad,marks[i+5],marks[i+6],dash,dash>0 ? marks[i+8] : endRad,m0,m1);
    for (let v=Math.floor((Math.min(b,z)-pad)/4);v<=(Math.max(b,z)+pad)/4;v++) {
      for (let u=Math.floor((Math.min(a,x)-pad)/4);u<=(Math.max(a,x)+pad)/4;u++) {
        const ix=(u>>2)-x0, iz=(v>>2)-z0;
        if (ix<0||iz<0||ix>=w||iz>=h) continue;
        const id=page[ix+w*iz];
        if (!id) continue;
        const j=(id-1)*16+(v&3)*4+(u&3);
        (cells[j]??=[]).push(line);
        entries++;
      }
    }
  }
  const base=8+page.length, bin=base+field.length/4, refs=bin+cells.length+1, lines=refs+entries;
  const data=new Uint32Array(lines+list.length);
  data.set([x0,z0,w,h,base,bin,refs,lines]);
  data.set(page,8);
  data.set(new Uint32Array(field.buffer,field.byteOffset,field.length/4),base);
  let at=refs;
  for (let j=0;j<cells.length;j++) {
    data[bin+j]=at;
    if (cells[j]) for (const line of cells[j]) data[at++]=lines+line;
  }
  data[bin+cells.length]=at;
  new Float32Array(data.buffer).set(list,lines);
  return data;
}

// Road shading and meadow planting read the same four texels across page seams.
const fieldLookup = (group, binding) => /* wgsl */`
@group(${group}) @binding(${binding}) var<storage,read> ground: array<u32>;
fn mapPage(p:vec2f)->u32 {
  let ij=vec2i(floor(p/16.0))-vec2i(i32(ground[0]),i32(ground[1]));
  if (any(vec2u(ij)>=vec2u(ground[2],ground[3]))) { return 0u; }
  return ground[8u+u32(ij.y)*ground[2]+u32(ij.x)];
}
fn fieldFetch(base:u32, i:u32)->u32 {
  return (ground[base+(i>>2u)]>>((i&3u)*8u))&255u;
}
fn fieldCorners(page:u32,uv:vec2f)->vec4u {
  let ij=vec2u(uv);
  let a=ij.x+34u*ij.y;
  let b=ground[4]+(page-1u)*289u;
  return vec4u(fieldFetch(b,a),fieldFetch(b,a+1u),fieldFetch(b,a+34u),fieldFetch(b,a+35u));
}
struct Blend {d:vec4f, label:vec4u, mask:vec2f, gravel:f32}
fn fieldBlend(c:vec4u,uv:vec2f)->Blend {
  let tag=c&vec4u(15u);
  let soft=tag==vec4u(10u);
  let fine=c>>vec4u(4u);
  let label=select(tag,select(vec4u(0u),vec4u(1u),fine>=vec4u(8u)),soft);
  let t=fract(uv);
  let w=vec4f(1.0-t.x,t.x,1.0-t.x,t.x)*vec4f(1.0-t.y,1.0-t.y,t.y,t.y);
  // In the few soft margins the high nibble is the gravel share.
  // Sample in exactly the same coordinates as SurveyRoad.cover.
  let share=select(vec4f(label),vec4f(fine)/15.,soft);
  let gravel=select(-1.,dot(w,share),any(soft)&&all(label<vec4u(2u)));
  // Decide ties in the packed units before the conversion to metres.
  let d=w*select(vec4f(fine)-.5,abs(2.*vec4f(fine)-15.),soft);
  let full=dot(d,vec4f(1.0));
  let g=2.0*dot(d,select(vec4f(0.),vec4f(1.),label==vec4u(1u)))-full;
  let h=2.0*dot(d,select(vec4f(0.),vec4f(1.),label>=vec4u(2u)))-full;
  return Blend(d*.042,label,vec2f(g,h)*.042,gravel);
}`;

const GROUND_SHADER = /* wgsl */`
${fieldLookup(1,6)}
fn number(k:u32)->f32 {return bitcast<f32>(ground[k]);}
fn fieldColor(tag:u32)->vec3f {
  switch(tag) {
    case 3u: {return vec3f(.79,.79,.75);}
    case 4u: {return vec3f(.58,.034,.018);}
    case 5u: {return vec3f(.94,.63,.045);}
    case 6u: {return vec3f(.035,.20,.105);}
    case 7u: {return vec3f(.03,.13,.4);}
    case 8u: {return vec3f(.037,.044,.051);}
    default: {return vec3f(.065,.37,.67);}
  }
}
struct Field {mask:vec2f, paint:vec4f, gravel:f32}
fn groundField(page:u32,p:vec2f,px:f32)->Field {
  if (page==0u) { return Field(vec2f(-1.),vec4f(0.),-1.); }
  let uv=fract(p/16.0)*32.0+.5;
  let c=fieldCorners(page,uv);
  // With four saturated distances the whole filter footprint lies
  // inside one material. Preserve the fractional path at loose edges.
  if (c.x>=240u && c.x<250u && all(c==vec4u(c.x))) {
    if(c.x==240u){return Field(vec2f(-1.),vec4f(0.),-1.);}
    if(c.x==241u){return Field(vec2f(1.,-1.),vec4f(0.),-1.);}
    if(c.x==242u){return Field(vec2f(-1.,1.),vec4f(0.),-1.);}
    return Field(vec2f(-1.,1.),vec4f(fieldColor(c.x-240u),1.),-1.);
  }
  let mixAt=fieldBlend(c,uv);
  let d=mixAt.d; let full=dot(d,vec4f(1.0));
  let label=mixAt.label;
  var color=vec4f(0.);
  if (label.x>2u && all(label==vec4u(label.x))) {
    color=vec4f(fieldColor(label.x),1.);
  } else if (any(label>vec4u(2u))) {
    var total=0.;
    for(var k=0u;k<4u;k++){
      if(label[k]>2u){total+=d[k];color+=vec4f(fieldColor(label[k]),1.)*d[k];}
    }
    let aa=clamp(px*.5,.041,.51);
    var rgb=color.rgb/max(.0001,total);
    if (any((label>vec4u(2u)) & (label!=vec4u(label.x)))) {
      // Use the same physical filter width between two paint colours
      // as between paint and asphalt. A plain weighted average smears
      // the red/yellow boundary over the full half-metre cell.
      for(var k=0u;k<4u;k++) {
        if (label[k]>2u) {
          let mass=dot(d,select(vec4f(0.),vec4f(1.),label==vec4u(label[k])));
          rgb=mix(rgb,fieldColor(label[k]),smoothstep(0.,aa,2.*mass-total));
        }
      }
    }
    color=vec4f(rgb,smoothstep(-aa,aa,2.0*total-full));
  }
  return Field(mixAt.mask,color,mixAt.gravel);
}

fn linesAt(p:vec2f, page:u32, gx:vec2f,gy:vec2f)->vec4f {
  if (page==0u) { return vec4f(0.); }
  let sub=vec2u(fract(p/16.0)*4.0);
  let j=ground[5]+16u*(page-1u)+sub.y*4u+sub.x;
  let end=ground[j+1u];
  var result=vec4f(0.);
  for(var k=ground[j];k<end;k++) {
    let b=ground[k];
    let v=p-vec2f(number(b),number(b+1u));
    let axis=vec2f(number(b+2u),number(b+3u));
    let span=number(b+4u);
    let r0=number(b+5u);
    let dash=number(b+8u);
    let gap=number(b+9u);
    let side=vec2f(-axis.y,axis.x);
    let q=vec2f(dot(v,axis),dot(v,side));
    let t=saturate(q.x/span);
    let r=select(mix(r0,gap,t),r0,dash>0.);
    if (abs(q.y)>r+.84 || abs(q.x-.5*span)>r+.5*span+.55) {continue;}
    // Hermite graph in the chord's own coordinates. Use its local
    // tangent for normal distance, caps and pixel footprint.
    let start=number(b+10u);
    let finish=number(b+11u);
    let slope=mix(start,-finish,t);
    let height=span*t*(1.-t)*slope;
    let derivative=(1.-2.*t)*slope-t*(1.-t)*(start+finish);
    let tangent=normalize(vec2f(1.,derivative));
    let delta=q-vec2f(t*span,height);
    let u=clamp(dot(delta,tangent),-t*span/tangent.x,(1.-t)*span/tangent.x);
    let d=length(delta-u*tangent);
    if (d>r+.52) {continue;}
    let ortho=tangent.x*side-tangent.y*axis;
    let aa=clamp(abs(dot(gx,ortho))+abs(dot(gy,ortho)),.005,1.03);
    let m=u32(number(b+6u));
    var l=number(b+7u)+t*span+u*tangent.x;
    var alpha=cov(d,-r,r,aa);
    if (dash>0. || m==8u) {
      // Start distance is measured along the stroke. Accumulate arc
      // length, too, or a bent segment loses phase at its next knot.
      // Simpson's rule on the squared slope of this shallow cubic.
      let mid=t*.5;
      let dm=(1.-2.*mid)*mix(start,-finish,mid)-mid*(1.-mid)*(start+finish);
      l+=span*t*(start*start+4.*dm*dm+derivative*derivative)/12.;
      if (dash>0.) {
        let along=axis*tangent.x+side*tangent.y;
        let wl=clamp(abs(dot(gx,along))+abs(dot(gy,along)),.005,dash+gap);
        let phase=fract((l+.5*gap)/(dash+gap))*(dash+gap)-.5*gap;
        alpha*=mix(cov(phase,0.,dash,wl),dash/(dash+gap),smoothstep(.45,1.,wl/(dash+gap)));
      }
    }
    var col=vec3f(.74,.74,.705);
    if (m==4u) {col=vec3f(.55,.036,.026);}
    if (m==8u) {
      let along=axis*tangent.x+side*tangent.y;
      let wl=abs(dot(gx,along))+abs(dot(gy,along));
      col=mix(vec3f(.58,.036,.025),col,halfWave(l/4.,wl/4.));
    }
    if (m==9u) {col=vec3f(.34,.325,.31);}
    if (m==5u) {col=vec3f(.91,.64,.06);}
    if (alpha>result.a || (alpha==result.a && m!=4u)) {result=vec4f(col,alpha);}
  }
  return result;
}`;

export { groundPages, fieldLookup, GROUND_SHADER };
