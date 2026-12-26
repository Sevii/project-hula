// Original low-resolution artwork. All board coordinates here are in logical pixels.
const Art = (() => {
  const fox = [
    "  888             888  ",
    "  8OO8           8OO8  ",
    "  8OYO8         8OYO8  ",
    "  8OYYO888888888OYYO8  ",
    "  8OYYOOOOOOOOOOOYYO8  ",
    "  8OOOYYYYYYYYYYYOOO8  ",
    "  8OOYYYYYYYYYYYYYOO8  ",
    " 8OOOYYYYYYYYYYYYYOOO8 ",
    " 8OOYYYYYYYYYYYYYYYOO8 ",
    "8OOOY888YYYYYYY888YOOO8",
    "8WOOO8W8YYYYYYY8W8OOOW8",
    " 8WWO888YYWWWYY888OWW8 ",
    " 8WWWWWWW88888WWWWWWW8 ",
    "  8WWWWWWW888WWWWWWW8  ",
    "   88WWWWWWWWWWWWW88   ",
    "     8TTTTTTTTTTT8     ",
    "   888GGGGGTTTGGG8  888",
    "   8TGGOOWWWWWOOO888WW8",
    "  8GG8DOOWWWWWOOD8OOOW8",
    "  8888DDOWWWWWODD8OOD8 ",
    "     8DDD8OOO8DDD8DD8  ",
    "     8PPP88888PPP888   ",
    "     88888   88888     "
  ];
  const flag = [
    "   YYY              ",
    "  YWWWY             ",
    "   YYY              ",
    "    L KKKKKK        ",
    "    L KYYYYYKKK    K",
    "    L KYWWYYYYYKKKKK",
    "    L KYWYYYYYYYYYK ",
    "    L KYYYYYYYYYYK  ",
    "    L KYYYYYOYYYYYK ",
    "    L KOOOOOOOYYYYYK",
    "    L KKKKKKOOOOOOOK",
    "    L       KKKKKKKK",
    "    L               ",
    "    L               ",
    "    L               ",
    "    L               ",
    "    L               ",
    "   KKK              ",
    " KKKLKKK            ",
    "KKLLLLKKK           "
  ];
  const palette = {
    "8":"#291831", O:"#f2742d", Y:"#ffb749", W:"#fff5d5", T:"#67fcd1", G:"#13aaa0",
    D:"#b74931", P:"#653043", K:"#ae5830", L:"#ffe090"
  };
  function sprite(c, data, x, y, scale) {
    const w = data[0].length;
    for (let j=0; j<data.length; ++j) {
      for (let i=0; i<w; ++i) {
        const color = palette[data[j][i]];
        if (!color) continue;
        const u = Math.round((i-w/2)*scale), v = Math.round((j-data.length/2)*scale);
        c.fillStyle=color;
        c.fillRect(x+u,y+v, Math.round((i+1-w/2)*scale)-u, Math.round((j+1-data.length/2)*scale)-v);
      }
    }
  }

  function brand() {
    const c = document.getElementById("wordmark").getContext("2d");
    const letters = {
      B:["11110","11001","11001","11110","11001","11001","11110"],
      U:["11001","11001","11001","11001","11001","11001","01110"],
      R:["11110","11001","11001","11110","11100","11010","11001"],
      O:["01110","11001","11001","11001","11001","11001","01110"],
      W:["1100001","1100001","1100001","1101001","1101001","1101001","0110110"]
    };
    const mark=["111111111","100000001","101111101","101000101","101010101","100010001","111011111","000000001","111111101"];
    function draw(rows,x,y,s,col) {
      c.fillStyle=col;
      rows.forEach((row,j)=>[...row].forEach((ch,i)=>{ if(ch==="1") c.fillRect(x+i*s,y+j*s,s,s); }));
    }
    draw(mark,0,5,4,"#148f92"); draw(mark,0,2,4,"#7efadb");
    let x=50;
    for(const ch of "BURROW") {
      draw(letters[ch],x,7,5,"#726890"); draw(letters[ch],x,3,5,"#fffae9");
      x+=letters[ch][0].length*5+7;
    }
    sprite(document.getElementById("fox-icon").getContext("2d"),fox,13,13,1);
    sprite(document.getElementById("flag-icon").getContext("2d"),flag,14,13,1);
  }

  function seedRandom(seed) {
    return () => ((seed = (Math.imul(seed,1664525)+1013904223)>>>0) / 4294967296);
  }
  function box(c,x,y,w,h,col) {
    c.fillStyle=col;
    c.fillRect(Math.floor(x),Math.floor(y),Math.ceil(w),Math.ceil(h));
  }
  function glow(c,x,y,r,col) {
    const g=c.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,col); g.addColorStop(1,col.slice(0,7)+"00");
    box(c,x-r,y-r,r*2,r*2,g);
  }
  function spark(c,x,y,col,len=2) {
    box(c,x-len,y,2*len+1,1,col); box(c,x,y-len,1,2*len+1,col);
  }
  function vine(c,x,y,len,rng,dim=false) {
    const colors=dim ? ["#161932","#191b38","#1e2242"] : ["#174957","#248072","#44bb8e"];
    for(let j=0;j<len;++j) {
      if(rng()<.24) x+=rng()<.5?-1:1;
      box(c,x,y+j,1,1,colors[0]);
      if (rng()>.28) continue;
      const dir=rng()<.5?-1:1;
      for(let a=0;a<4;a++) {
        box(c,x+dir*a,y+j+a,dir*2,2,colors[a<2?1:0]);
        if(a<3)box(c,x+dir*(a+1),y+j+a,dir,1,colors[2]);
      }
    }
  }
  function crystal(c,x,y,h,lean) {
    for(let j=0; j<h; ++j) {
      const w=Math.ceil(Math.min(j*.55+1,h*.20,(h-j)*.6+1));
      const mid=x+Math.round((h-j)*lean);
      box(c,mid-w,y-h+j,2*w+1,1,"#182856");
      box(c,mid-w+1,y-h+j,w,1,j<h*.33?"#c5f9fc":"#47dbd1");
      box(c,mid+1,y-h+j,w-1,1,j<h*.33?"#3edcdb":"#347dac");
      box(c,mid,y-h+j,1,1,j<h*.67?"#96ffed":"#37a6bf");
    }
  }
  function cluster(c,x,y,s=1) {
    glow(c,x,y-8*s,22*s,"#39fff840");
    crystal(c,x-3,y,11*s,-.45); crystal(c,x+4,y,10*s,.42); crystal(c,x,y,17*s,.1);
  }
  function backdrop() {
    const canvas=document.getElementById("cave");
    const w=canvas.width=Math.round(innerWidth/3),h=canvas.height=Math.round(innerHeight/3);
    const c=canvas.getContext("2d"), rng=seedRandom(450);
    const grad=c.createLinearGradient(0,0,0,h);
    grad.addColorStop(0,"#101126"); grad.addColorStop(.6,"#171a36"); grad.addColorStop(1,"#282346");
    box(c,0,0,w,h,grad);
    glow(c,w*.25,h*.44,h*.75,"#37439a33");
    for(let i=0;i<w*h*.002;i++) {
      const x=rng()*w,y=rng()*h;
      if(i%14===0) spark(c,x,y,"#504776",1);
      else box(c,x,y,1,1,rng()<.1?"#8177a7":"#41416b");
    }
    // Receding walls of the cavern, with pillars on either side.
    ["#1a1a38","#13152d","#0c1023","#0a0c1c"].forEach((color,k)=>{
      let jitter=0;
      for(let x=0;x<w;x+=3) {
        const edge=Math.max(0,1-Math.min(x,w-x)/w*5);
        jitter=jitter*.89+rng()*6-3;
        const rise=h*(.19-.052*k+edge*edge*(.36-k*.06)) + jitter + 4*Math.sin(k+x*.12);
        box(c,x,h-rise,3,rise+3,color);
        if(rng()<.14) {
          const length=(rng()*h*.10+3)*(edge+.5);
          for(let j=0;j<length;j++) {
            const a=Math.round(6*(1-j/length));
            box(c,x-a,h-rise-j,1+a*2,1,color);
          }
        }
      }
    });
    for(let i=0;i<12;i++) vine(c,i%2?w-rng()*w*.09:rng()*w*.09,0,h*(rng()*.28+.08),rng,true);
    c.globalAlpha=.28;
    if(w>320) { cluster(c,w*.047,h*.9,1.5); cluster(c,w*.94,h*.93,1.2); }
  }

  // The static floor is rebuilt once per move. Shimmer and sprites use a separate layer.
  const base=document.createElement("canvas");
  base.width=base.height=320;
  const pad=24, span=272;
  const point=(run,p)=>run.xy(p).map(v=>Math.round(pad+(v+.5)*span/run.n));
  function wall(c,x,y,w,h) {
    box(c,x-1,y-1,w+2,h+4,"#13152e");
    box(c,x,y+2,w,h,"#393655");
    box(c,x,y,w,h,"#777597");
    box(c,x,y,w,1,"#a2a1bc");
    box(c,x,y,1,h,"#9793ae");
    box(c,x+w-1,y,1,h,"#525578");
    for(let i=9;i<Math.max(w,h)-3;i+=12) {
      if(w>h)box(c,x+i,y,1,h+2,"#484868");
      else box(c,x,y+i,w,1,"#484868");
    }
  }

  function frame(c) {
    const rng=seedRandom(182);
    for(const [inset,color] of [[11,"#080b1b"],[13,"#28253f"],[15,"#5a5684"],[17,"#303450"]]) {
      const w=320-2*inset;
      // Cut corners on the outside of the frame.
      for(const t of [0,2]) {
        box(c,inset+6-t*2,inset+t,w-12+t*4,8-t,color);
        box(c,inset+6-t*2,320-inset-8,w-12+t*4,8-t,color);
      }
      box(c,inset,inset+6,8,w-12,color);
      box(c,320-inset-8,inset+6,8,w-12,color);
    }
    for(let j=0;j<4;j++){
      c.save(); c.translate(160,160); c.rotate(Math.PI/2*j); c.translate(-160,-160);
      for(let i=0;i<16;i++){
        const x=i*17+24;
        box(c,x,14,16,8,"#343552");
        box(c,x,14,16,5,rng()>.5?"#59587b":"#52557a");
        box(c,x,14,16,1,"#8583a1");
        box(c,x+2+rng()*6,16,3+rng()*6,1,"#67688a");
        box(c,x,21,16,1,"#232643");
        if(i%4===0)box(c,x,15,1,5,"#8583a1");
      }
      box(c,12,12,13,13,"#191831"); box(c,13,13,11,10,"#6e6a8d");
      box(c,14,14,9,9,"#474b70"); box(c,16,16,5,5,"#252a4a");
      box(c,17,17,3,3,"#b1afcf"); box(c,18,18,2,2,"#7c77a1");
      c.restore();
    }
    for(const [x,y] of [[35,14],[65,13],[244,14],[274,14],[25,301],[72,302],[256,303],[286,301]]) {
      for(let i=0;i<42;i++) {
        const u=x+Math.round(rng()*40-20);
        const v=y+Math.floor(rng()*6-4);
        box(c,u,v,3+rng()*4,3,"#174350"); box(c,u,v,2+rng()*3,1,rng()>.5?"#32957c":"#26716a");
      }
    }
    for(const [x,l] of [[15,46],[25,19],[48,22],[72,11],[239,12],[278,21],[300,35],[307,51]])
      vine(c,x,14,l,rng);
    cluster(c,32,305,1.34); cluster(c,292,305,1.12); cluster(c,268,15,.8);
    for(const [x,y] of [[54,305],[64,307],[275,308],[15,280],[305,47],[35,14],[45,14]]) {
      const w=rng()>.6?4:3;
      box(c,x,y-5,2,6,"#e7b68f"); box(c,x-w,y-6,w*2+2,3,"#a0456a");
      box(c,x-w+1,y-7,w*2,3,"#f57a71"); box(c,x-w+2,y-8,w*2-2,2,"#ffb58c");
      box(c,x,y-7,1,1,"#fff0bc");
    }
  }

  function terrain(run,show,solution) {
    const c=base.getContext("2d"), n=run.n, cell=span/n, rng=seedRandom(771);
    c.clearRect(0,0,320,320);
    box(c,19,19,282,282,"#10122b");
    const boundary=i=>pad+Math.round(i*cell);
    for(let p=0;p<n*n;p++){
      const [a,b]=run.xy(p), x=boundary(a), y=boundary(b), w=boundary(a+1)-x,h=boundary(b+1)-y;
      const lit=show||run.visible.has(p);
      const [cx,cy]=point(run,p);
      box(c,x,y,w,h,lit?"#393e60":"#191d3c");
      box(c,x+1,y+1,w-2,h-2,lit?"#4b5376":"#202547");
      box(c,x+2,y+2,w-4,h-4,lit?"#454c6d":"#1e2343");
      if(!lit) {
        // Unknown rooms share a pattern that is independent of the hidden walls.
        for(let i=0;i<cell*cell*.012;i++) {
          box(c,x+3+rng()*(w-8),y+3+rng()*(h-7),1+rng()*2,1,rng()>.5?"#25294d":"#191f40");
        }
        for(const dir of [-1,1]) {
          for(let i=0;i<4;i++) {
            box(c,cx+dir*i,cy+3-i,1,1,"#383e66");
            box(c,cx+dir*i,cy-3+i,1,1,"#383e66");
          }
        }
      } else {
        for(let i=0;i<cell*cell*.008;i++) {
          const xx=x+3+rng()*(w-10), yy=y+4+rng()*(h-10);
          box(c,xx,yy,1+rng()*4,1+rng(),rng()>.5?"#4f5677":"#3e4567");
        }
        box(c,x+3,y+2,w-6,1,"#616688");
        if(run.visits[p])glow(c,cx,cy,cell*.72,"#24938b66");
      }
    }
    // Only the edges of occupied cells are examined until the map is revealed.
    const thickness=Math.max(3,Math.round(6-n/4));
    for(let p=0;p<n*n;p++) {
      const [x,y]=run.xy(p), u=boundary(x),v=boundary(y);
      for(const d of [1,2]) {
        if((d===1 && x===n-1)||(d===2 && y===n-1))continue;
        if(!show && !run.visits[p] && !run.visits[p+run.delta[d]])continue;
        if(run.tiles[p]&(1<<d))continue;
        const half=thickness>>1;
        if(d===1)wall(c,boundary(x+1)-half,v-half,thickness,boundary(y+1)-v+thickness);
        else wall(c,u-half,boundary(y+1)-half,boundary(x+1)-u+thickness,thickness);
      }
    }
    function trail(path,col,size) {
      for(let i=1;i<path.length;i++) {
        const [x,y]=point(run,path[i-1]), [u,v]=point(run,path[i]);
        if(x===u&&v===y)continue;
        const steps=Math.ceil(cell/7);
        for(let j=1;j<=steps;j++) {
          box(c,x+(u-x)*j/steps-1,y+(v-y)*j/steps-1,size,size,col);
        }
      }
    }
    trail([run.start,...run.log.map(t=>t.to)],"#7ce8d7",2);
    if(solution)trail(run.solution(),"#ffd277",3);
    if(!run.stop)run.view.forEach((distance,d)=>{
      if(!distance)return;
      const [a,b]=point(run,run.pos+run.delta[d]),[x,y]=point(run,run.pos);
      c.save(); c.translate(Math.round((x+a)/2),Math.round((y+b)/2)); c.rotate(Math.PI*d/2);
      for(let j=0;j<4;j++)for(const dir of [1,-1])box(c,j*dir-1,j-2,2,2,"#8bffe1");
      c.restore();
    });
    frame(c);
  }

  function paint(c,run,t,offset) {
    c.clearRect(0,0,320,320);
    c.drawImage(base,0,0);
    const scale=Math.min(1.85,8.4/run.n);
    const [gx,gy]=point(run,run.goal);
    const [x,y]=point(run,run.pos);
    const wave=Math.sin(t/490);
    glow(c,gx,gy,scale*25,"#ffb62f47");
    if(run.pos!==run.goal) {
      box(c,gx-7*scale,gy+9*scale,10*scale,2*scale,"#101023a0");
      sprite(c,flag,gx+2,gy,scale);
      spark(c,gx+Math.round(scale*8),gy+Math.round(scale*(4+wave)),"#ffe185",wave>.25?2:1);
      spark(c,gx-Math.round(scale*9),gy-Math.round(scale*(4+wave)),"#fff0af",wave<0?2:1);
    }
    c.save(); c.translate(x+offset[0],y+offset[1]);
    glow(c,0,0,scale*22,run.stop==="goal"?"#ffcd6777":"#63fedc46");
    box(c,-9*scale,8*scale,18*scale,3*scale,"#15102ea0");
    sprite(c,fox,0,Math.round(Math.sin(t/290)),scale);
    c.restore();
    for(const [p,q] of [[18,283],[44,292],[281,287],[269,6],[68,12]]) {
      if(Math.sin(t/520+p)>.4)spark(c,p,q,"#a2ffe1",1);
    }
    if(run.stop==="goal") {
      const random=seedRandom(103);
      for(let i=0;i<42;i++){
        const u=27+random()*266,v=22+(random()*274+t*(.02+random()*.025))%274;
        box(c,u+Math.sin(i+t*.002)*4,v,2,i%3+1,["#ff9a6b","#ffe68e","#8fffd8"][i%3]);
      }
    }
  }
  return {brand,backdrop,terrain,paint,point};
})();
