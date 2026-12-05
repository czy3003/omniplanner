/* Liquid field adapted from Molten Ink Template, MIT (c) 2026 Kedhareswer Naidu.
   See MOLTEN-LICENSE.txt. State orb and Streamlit lifecycle integration are local. */
const activeRenders = new WeakMap();
export default function(component) {
  const root = component.parentElement;
  // CCv2 may call the renderer again for changed data without unmounting it.
  activeRenders.get(root)?.();
  const data = component.data || {};
  const stage = root.querySelector('.molten-stage');
  const canvas = root.querySelector('.molten-ink');
  const orb = root.querySelector('.molten-orb');
  const ambientCanvas = root.querySelector('.molten-ambient');
  const label = root.querySelector('.molten-state');
  const labels = {IDLE:'准备就绪',EXECUTING:'正在处理请求',SUSPENDED:'等待你的确认',
    COMPLETED:'本轮处理结束',PARTIAL:'请核对未完成任务',FAILED:'执行遇到问题',
    UNKNOWN:'执行结果待核对',REJECTED:'已拒绝发送',SESSION_LIMIT_REACHED:'请新建会话'};
  label.textContent = labels[data.status] || data.status || '准备就绪';
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const enabled = data.motion !== false && !reduce;
  const vertex = 'attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}';
  const fragment = `precision mediump float;
    uniform vec2 res; uniform vec3 pts[32]; uniform int count;
    uniform float clock; uniform float mode;
    void main(){
      vec2 q=vec2(gl_FragCoord.x,res.y-gl_FragCoord.y);
      float f=0.;
      for(int i=0;i<32;i++){if(i>=count)break;
        vec2 d=q-pts[i].xy;
        float k=clamp(1.-dot(d,d)/(4.*pts[i].z*pts[i].z+.01),0.,1.);
        f+=2.37*k*k*k;
      }
      float a=smoothstep(.88,1.04,f);
      float edge=1.-smoothstep(1.,1.8,f);
      vec3 ink=vec3(.065,.067,.055);
      vec3 silver=vec3(.78,.79,.73)+.08*sin(q.x*.04+clock*.5);
      vec3 col=mix(ink,silver,edge*.85);
      if(mode>.5)col=mix(vec3(.96,.83,0.),vec3(.18,.19,.12),edge*.8);
      gl_FragColor=vec4(col,a);
    }`;
  function painter(target) {
    const gl=target.getContext('webgl',{alpha:true,antialias:false,premultipliedAlpha:false});
    if(!gl)return null;
    const shaders=[];
    function shader(type,source){
      const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);shaders.push(s);
      return gl.getShaderParameter(s,gl.COMPILE_STATUS)?s:null;
    }
    const vs=shader(gl.VERTEX_SHADER,vertex),fs=shader(gl.FRAGMENT_SHADER,fragment);
    if(!vs||!fs)return null;
    const program=gl.createProgram();gl.attachShader(program,vs);gl.attachShader(program,fs);
    gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))return null;
    gl.useProgram(program);
    const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
    const location=gl.getAttribLocation(program,'p');gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location,2,gl.FLOAT,false,0,0);
    const u={};for(const n of ['res','pts','count','clock','mode'])u[n]=gl.getUniformLocation(program,n);
    return {draw(points,t,mode){
      const b=target.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,1.5);
      const w=Math.max(1,Math.round(b.width*d)),h=Math.max(1,Math.round(b.height*d));
      if(target.width!==w||target.height!==h){target.width=w;target.height=h;}
      gl.viewport(0,0,w,h);gl.useProgram(program);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
      const p=new Float32Array(96);points.slice(-32).forEach((x,i)=>p.set([x.x*d,x.y*d,x.r*d],i*3));
      gl.uniform2f(u.res,w,h);gl.uniform3fv(u.pts,p);gl.uniform1i(u.count,Math.min(points.length,32));
      gl.uniform1f(u.clock,t);gl.uniform1f(u.mode,mode);gl.drawArrays(gl.TRIANGLES,0,3);
    },dispose(){gl.deleteBuffer(buffer);gl.deleteProgram(program);shaders.forEach(s=>gl.deleteShader(s));}};
  }
  const ink=painter(canvas),ball=painter(orb),ambient=enabled?painter(ambientCanvas):null;
  // MorphOrb's gaussian field and "amoeba" placement, adapted to the native
  // chat avatar size and Molten palette. A single GL painter feeds every 2D
  // avatar, so long histories do not exhaust browser WebGL contexts.
  function createMorphAvatars() {
    const surface=document.createElement('canvas');
    surface.width=surface.height=64;
    const gl=surface.getContext('webgl',{alpha:true,premultipliedAlpha:true,antialias:false});
    if(!gl)return null;
    const vs=`attribute vec2 a;varying vec2 v;
      void main(){v=a;gl_Position=vec4(a,0.,1.);}`;
    const fs=`precision mediump float;varying vec2 v;uniform vec4 blobs[6];
      float field(vec2 p){float f=0.;for(int i=0;i<6;i++){
        vec2 d=p-blobs[i].xy;f+=blobs[i].w*exp(-dot(d,d)/(blobs[i].z*blobs[i].z));}
        return f;}
      void main(){float f=field(v);float a=smoothstep(.20,.55,f);
        vec3 c=mix(vec3(.24,.22,.07),vec3(.77,.64,0.),smoothstep(.20,.65,f));
        c=mix(c,vec3(.965,.83,0.),smoothstep(.65,1.15,f));
        gl_FragColor=vec4(c*a,a);}`;
    const program=gl.createProgram(),shaders=[];
    for(const [type,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
      const shader=gl.createShader(type);gl.shaderSource(shader,src);gl.compileShader(shader);
      shaders.push(shader);if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)){
        shaders.forEach(s=>gl.deleteShader(s));gl.deleteProgram(program);return null;}
      gl.attachShader(program,shader);
    }
    gl.bindAttribLocation(program,0,'a');gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))return null;
    const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
    const location=gl.getUniformLocation(program,'blobs[0]'),avatars=new Map();
    const points=new Float32Array(24);
    function sync(){
      for(const [image,entry] of avatars)if(!image.isConnected){entry.canvas.remove();avatars.delete(image);}
      const images=[...document.querySelectorAll('[data-testid="stChatMessage"] img')]
        .filter(image=>image.getAttribute('src')===data.avatar_uri);
      for(const image of images){
        if(avatars.has(image))continue;
        const target=image.parentElement,layer=document.createElement('canvas');
        const ctx=layer.getContext('2d');if(!ctx)continue;
        layer.width=layer.height=64;layer.setAttribute('data-molten-orb','');
        layer.setAttribute('aria-hidden','true');
        layer.style.cssText='position:absolute;pointer-events:none;';
        const previousPosition=target.style.position;
        target.style.position='relative';target.appendChild(layer);image.style.opacity='0';
        avatars.set(image,{canvas:layer,ctx,previousPosition});
      }
    }
    sync();
    const area=document.querySelector('.st-key-molten_messages');
    const observer=new MutationObserver(sync);
    if(area)observer.observe(area,{childList:true,subtree:true});
    return {paint(time){
      if(gl.isContextLost()){
        for(const [image,entry] of avatars){image.style.opacity='';entry.canvas.hidden=true;}
        return;
      }
      const list=[...avatars.entries()];
      list.forEach(([image,entry],index)=>{
        const imageBox=image.getBoundingClientRect(),parentBox=image.parentElement.getBoundingClientRect();
        entry.canvas.style.left=(imageBox.left-parentBox.left)+'px';
        entry.canvas.style.top=(imageBox.top-parentBox.top)+'px';
        entry.canvas.style.width=imageBox.width+'px';entry.canvas.style.height=imageBox.height+'px';
        const box=entry.canvas.getBoundingClientRect();
        if(box.bottom<0||box.top>innerHeight)return;
        const thinking=data.status==='EXECUTING'&&index===list.length-1;
        const energy=thinking?1:.35;
        const phase=enabled?time*(thinking?1.5:.65)+index*.7:1.3;
        points.set([0,0,.2*1.7,.5],0);
        for(let k=0;k<5;k++){
          const angle=k*1.257+phase*.3;
          const distance=(.13+.07*Math.sin(phase*1.3+k*2.1)*(.5+energy))*1.7;
          points.set([Math.cos(angle)*distance,Math.sin(angle)*distance,.14*1.7,.4],(k+1)*4);
        }
        gl.viewport(0,0,64,64);gl.useProgram(program);gl.uniform4fv(location,points);
        gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);gl.drawArrays(gl.TRIANGLES,0,3);
        entry.ctx.clearRect(0,0,64,64);entry.ctx.drawImage(surface,0,0);
      });
    },dispose(){
      observer.disconnect();
      for(const [image,entry] of avatars){
        image.style.opacity='';image.parentElement.style.position=entry.previousPosition;entry.canvas.remove();
      }
      avatars.clear();gl.deleteBuffer(buffer);gl.deleteProgram(program);shaders.forEach(s=>gl.deleteShader(s));
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }};
  }
  const morphAvatars=createMorphAvatars();
  if(!ink)canvas.hidden=true;
  if(!ball){orb.hidden=true;root.querySelector('.orb-fallback').hidden=false;}
  let trail=[],ambientTrail=[],pointer=null,ambientPointer=null,raf=0,last=0,alive=true;
  const onMove=e=>{const b=stage.getBoundingClientRect();
    const protectedArea=e.target instanceof Element&&e.target.closest('input,textarea,button,[data-testid="stChatMessage"],[class*="st-key-approval_panel_"]');
    ambientPointer=protectedArea?null:{x:e.clientX,y:e.clientY};
    pointer={x:e.clientX-b.left,y:e.clientY-b.top};
    if(pointer.x<0||pointer.y<0||pointer.x>b.width||pointer.y>b.height)pointer=null;
  };
  // Pointer motion stays in JS: it never triggers Python reruns or HTTP calls.
  if(enabled)window.addEventListener('pointermove',onMove,{passive:true});
  function frame(now){
    if(!alive)return;
    if(enabled)raf=requestAnimationFrame(frame);
    if(document.hidden||(enabled&&now-last<40))return;last=now;
    const t=now/1000;
    morphAvatars?.paint(t);
    if(ink&&enabled){
      trail=trail.filter(p=>t-p.born<.8);
      if(pointer){const prev=trail[trail.length-1];
        if(!prev||Math.hypot(pointer.x-prev.x,pointer.y-prev.y)>5)
          trail.push({...pointer,r:24+5*Math.sin(t*2),born:t});
      }
      ink.draw(trail.map(p=>({...p,r:p.r*Math.max(0,1-(t-p.born)/.8)})),t,0);
    }
    if(ambient){
      ambientTrail=ambientTrail.filter(p=>t-p.born<.7).slice(-6);
      if(ambientPointer)ambientTrail.push({...ambientPointer,r:42,born:t});
      ambient.draw(ambientTrail.map(p=>({...p,r:p.r*(1-(t-p.born)/.7)})),t,0);
    }
    if(ball){
      const b=orb.getBoundingClientRect(),cx=b.width/2,cy=b.height/2,scale=b.width/80;
      const moving=enabled&&(data.status==='EXECUTING'||data.status==='IDLE');
      const phase=moving?t:1.3;
      const energy=data.status==='EXECUTING'?1:.55;
      const points=Array.from({length:7},(_,i)=>{
        const a=i*Math.PI*2/7+phase*.5;
        const r=(12+3*Math.sin(phase*1.7+i))*scale;
        return {x:cx+Math.cos(a)*(10+energy*7)*scale,y:cy+Math.sin(a)*(10+energy*7)*scale,r};
      });
      ball.draw(points,t,1);
    }
  }
  raf=requestAnimationFrame(frame);
  // A stable, component-owned scrolling observer; never reaches into parent iframes.
  const scroll=document.querySelector('.st-key-molten_messages');
  let observer=null,follow=true;
  const onScroll=()=>{follow=scroll.scrollHeight-scroll.scrollTop-scroll.clientHeight<90;};
  if(scroll){scroll.addEventListener('scroll',onScroll,{passive:true});
    observer=new MutationObserver(()=>{if(follow)scroll.scrollTop=scroll.scrollHeight;});
    observer.observe(scroll,{childList:true,subtree:true});
  }
  const dispose=()=>{if(!alive)return;alive=false;cancelAnimationFrame(raf);window.removeEventListener('pointermove',onMove);
    if(observer)observer.disconnect();if(scroll)scroll.removeEventListener('scroll',onScroll);
    ink?.dispose();ball?.dispose();ambient?.dispose();morphAvatars?.dispose();
    if(activeRenders.get(root)===dispose)activeRenders.delete(root);};
  activeRenders.set(root,dispose);
  return dispose;
}
