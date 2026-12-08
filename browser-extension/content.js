/* Live play reads the rendered board. Public replays use saved local predictions. */
function renderedTick(counter) {
    const text = Array.from(counter.childNodes)
        .filter(node => node.nodeType === 3).map(node => node.textContent).join('');
    const match = text.match(/\bTurn\s+(\d+)(\.)?/i);
    return match ? 2 * Number(match[1]) + Number(Boolean(match[2])) : null;
}

function publicScores(table) {
    return Array.from(table.rows).flatMap(row => {
        const name = row.querySelector('.leaderboard-name');
        if (!name || row.cells.length < 3) return [];
        const number = cell => {
            const text = cell.textContent.trim().replace(/,/g,'');
            return /^\d+$/.test(text) ? Number(text) : NaN;
        };
        const army = number(row.cells[row.cells.length-2]);
        const land = number(row.cells[row.cells.length-1]);
        const classes = Array.from(name.classList).filter(c => c !== 'leaderboard-name');
        if (!Number.isSafeInteger(army) || !Number.isSafeInteger(land) || classes.length !== 1) return [];
        return [{color:classes[0],label:name.textContent.trim() || classes[0],army,land}];
    });
}

function readView(board, scores, ownColor, tick) {
    const firstRow = board.rows[0];
    const height = board.rows.length, width = firstRow?.cells.length ?? 0;
    if (height < 1 || width < 1 || height > 23 || width > 23) throw Error('支持最大 23×23 的标准地图。');
    const own = scores.find(score => score.color === ownColor);
    const opponent = scores.find(score => score.color !== ownColor);
    if (!own || !opponent || own.color === opponent.color) throw Error('请先选择己方。');
    const tiles = [];
    let maskedOwn = null;
    for (const row of board.rows) {
        if (row.cells.length !== width) throw Error('棋盘尚未就绪。');
        for (const cell of row.cells) {
            const cls = cell.classList;
            if (cls.contains('fog')) {
                const obstacle = ['obstacle','fog-city','fog-mountain','fog-observatory','fog-lookout'].some(c=>cls.contains(c));
                tiles.push({visible:false,type:obstacle?'obstacle':'fog',owner:null,army:null});
                continue;
            }
            if (['swamp','desert','tunnel','observatory','lookout'].some(c=>cls.contains(c))) throw Error('此模式暂不支持特殊地形。');
            const type = ['mountain','general','city'].find(c=>cls.contains(c)) || 'plain';
            const owner = cls.contains(own.color) ? 0 : cls.contains(opponent.color) ? 1 : -1;
            const number = Array.from(cell.childNodes).filter(n=>n.nodeType===3).map(n=>n.textContent).join('').trim();
            if (owner===0 && number==='50%' && maskedOwn===null) {
                // Own public total minus the other visible own stacks gives this one hidden label.
                maskedOwn = {visible:true,type,owner,army:0};
                tiles.push(maskedOwn);
                continue;
            }
            if (type !== 'mountain' && number && !/^\d+$/.test(number)) throw Error('当前格子的兵力数字被界面覆盖，等待下一帧。');
            tiles.push({visible:true,type,owner,army:type==='mountain'?0:Number(number)});
        }
    }
    if (tiles.filter(cell => cell.visible && cell.type==='general' && cell.owner===0).length !== 1) {
        throw Error('找不到所选玩家的可见己方王。');
    }
    // Detect a mismatched perspective or temporarily inconsistent DOM updates.
    // Own land is always fully visible, even when opponent positions are hidden.
    if (tiles.filter(cell=>cell.owner===0).length !== own.land) throw Error('己方领地与计分板尚未同步。');
    if (maskedOwn) {
        const remainder = own.army - tiles.reduce((total,tile)=>total+(tile.owner===0?tile.army:0),0);
        if (remainder < 1) throw Error('半兵选中格的兵力尚未与计分板同步。');
        maskedOwn.army = remainder;
    }
    return {height,width,tick,player:0,tiles,scores:[own,opponent].map(({army,land},player)=>({army,land,player}))};
}

function blockProbabilities(data, size) {
    const blocks = [];
    if (!data.probabilities) return blocks;
    for (let y=0;y<data.height;y+=size) for (let x=0;x<data.width;x+=size) {
        const w=Math.min(size,data.width-x),h=Math.min(size,data.height-y);
        let p=0;
        for (let dy=0;dy<h;dy++) for (let dx=0;dx<w;dx++) p+=data.probabilities[(y+dy)*data.width+x+dx];
        blocks.push({x,y,w,h,p});
    }
    return blocks;
}

function makePanel() {
    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;bottom:15px;right:12px;z-index:2147483647';
    const shadow = host.attachShadow({mode:'open'});
    shadow.innerHTML = `<style>
    section{width:min(308px,40vw);background:#151e2a;color:#eaf0f7;border:1px solid #435369;border-radius:10px;padding:10px;font:12.5px system-ui,sans-serif;box-shadow:0 6px 25px #0007}
    summary{cursor:pointer;font-weight:650} .row{display:flex;gap:5px;align-items:center;margin-top:6px;flex-wrap:wrap}
    button,select{border:1px solid #53677e;color:inherit;background:#26364a;border-radius:5px;padding:3px 5px;font-size:12px;max-width:100%}
    #status,#top,#connection{margin:6px 0;overflow-wrap:anywhere;line-height:1.45} #connection{color:#aab9cd}
    .badge{display:inline-block;padding:1px 5px;border-radius:4px;font-weight:650;font-size:11px;margin-right:4px}
    .conf-low{background:#334155;color:#cbd5e1} .conf-mid{background:#78350f;color:#fde68a} .conf-high{background:#14532d;color:#86efac}
    canvas{width:100%;display:block;background:#1a2331;border-radius:4px} [hidden]{display:none!important}
    </style><section><details open><summary>实时找王</summary>
    <div class="row"><span id="connection" role="status">正在检查本机模型服务…</span><button id="settings" type="button">设置</button></div>
    <div id="controls" hidden>
      <div class="row"><select id="own" aria-label="己方玩家"></select><button id="start" type="button">开始</button>
      <select id="size" aria-label="热力图区块大小"><option value="1">逐格</option><option value="3" selected>3×3</option><option value="5">5×5</option></select>
      <select id="layer" aria-label="地图显示"><option value="probability">概率图</option><option value="armies">兵力图</option></select></div>
      <div class="row"><select id="inferMode" aria-label="推理模式"><option value="auto">防误导(早期4×TTA+校准)</option><option value="cal1x">极速校准(1× T=1.15)</option><option value="raw1x">原始1×(未校准)</option></select>
      <select id="scaleMode" aria-label="热力图色阶"><option value="confidence">置信度色阶</option><option value="relative">相对满幅</option></select></div>
    </div>
    <p id="status" role="status">等待 1v1 对局…</p><canvas hidden width="440" height="440" aria-label="实时王位预测热力图"></canvas><p id="top"></p></details></section>`;
    document.body.append(host);
    return {host,own:shadow.querySelector('#own'),size:shadow.querySelector('#size'),layer:shadow.querySelector('#layer'),
        inferMode:shadow.querySelector('#inferMode'),scaleMode:shadow.querySelector('#scaleMode'),
        start:shadow.querySelector('#start'),status:shadow.querySelector('#status'),settings:shadow.querySelector('#settings'),
        connection:shadow.querySelector('#connection'),controls:shadow.querySelector('#controls'),
        top:shadow.querySelector('#top'),canvas:shadow.querySelector('canvas')};
}

function calcEntropyBits(probs) {
    if (!probs) return 0;
    let h = 0;
    for (const p of probs) if (p > 1e-12) h -= p * Math.log2(p);
    return h;
}

function topPeaks(blocks, size, limit = 3) {
    const sorted = [...blocks].sort((a, b) => b.p - a.p);
    const chosen = [];
    const sep = Math.max(size, 2);
    for (const blk of sorted) {
        const cx = blk.x + blk.w / 2, cy = blk.y + blk.h / 2;
        if (chosen.some(c => Math.abs(cx - (c.x + c.w / 2)) < sep && Math.abs(cy - (c.y + c.h / 2)) < sep)) continue;
        chosen.push(blk);
        if (chosen.length >= limit) break;
    }
    return chosen;
}

function draw(panel, data) {
    const {canvas,top} = panel, ctx=canvas.getContext('2d');
    ctx.clearRect(0,0,canvas.width,canvas.height);
    const size = Number(panel.size.value), armyMode = panel.layer.value === 'armies';
    const confScale = (panel.scaleMode?.value || 'confidence') === 'confidence';
    const blocks = blockProbabilities(data,size);
    const blocks3 = size === 3 ? blocks : blockProbabilities(data, 3);
    const best = blocks.length ? blocks.reduce((a,b)=>a.p>=b.p?a:b) : null;
    const best3p = blocks3.length ? blocks3.reduce((a,b)=>a.p>=b.p?a:b).p : 0;
    const entropy = Number.isFinite(data.entropy_bits) ? data.entropy_bits : calcEntropyBits(data.probabilities);
    const peaks = blocks.length ? topPeaks(blocks, size, 3) : [];
    // 置信度分级：按 3×3 区域最高概率判断（更贴合实战体感，不受 1×1 单格分散影响）
    const confLevel = data.known ? 'high' : best3p >= 0.55 ? 'high' : best3p >= 0.25 ? 'mid' : 'low';
    const visualGain = !confScale ? 1.0 : data.known ? 1.0 : Math.max(0.32, Math.min(1.0, 0.24 + 1.15 * best3p));
    const unit = canvas.width/Math.max(data.width,data.height);
    canvas.hidden = false;
    panel.size.disabled = armyMode;
    if (panel.scaleMode) panel.scaleMode.disabled = armyMode;
    if (!armyMode) for (const {x,y,w,h,p} of blocks) {
        const strength = (best && best.p ? p/best.p : 0) * visualGain;
        ctx.fillStyle = `rgb(${Math.round(22+222*strength)},${Math.round(37+133*strength)},${Math.round(55-12*strength)})`;
        ctx.fillRect(x*unit,y*unit,w*unit,h*unit);
        ctx.strokeStyle = '#b7c5d560'; ctx.lineWidth = 1;
        ctx.strokeRect(x*unit,y*unit,w*unit,h*unit);
    }
    const totals = [0,0,0];
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    for (let index=0;index<data.width*data.height;index++) {
        const x=index%data.width, y=Math.floor(index/data.width);
        const terrain=data.attributes?.[index], visible=data.visible?.[index];
        const mountain=terrain===2 || terrain===6;
        const owner=data.owners?.[index], army=Math.abs(data.signed_army?.[index] || 0);
        if (armyMode) {
            ctx.fillStyle = !visible ? mountain ? '#35404e' : '#232a35' : mountain ? '#5c6470' :
                owner===1 ? '#b33e48' : owner===2 ? '#3564ad' : '#363e49';
            ctx.fillRect(x*unit,y*unit,unit,unit);
            ctx.strokeStyle='#10151d'; ctx.lineWidth=1; ctx.strokeRect(x*unit,y*unit,unit,unit);
        }
        const symbol=mountain?'▲':terrain===3?'城':terrain===4&&visible?'♛':'';
        if (symbol) {
            ctx.fillStyle=visible?'#f8f9fc':'#b9c5d4'; ctx.font=`${unit*.49}px sans-serif`;
            const offset=armyMode&&visible&&!mountain&&army ? .24 : .5;
            ctx.fillText(symbol,(x+offset)*unit,(y+offset)*unit);
        }
        if (visible && owner>=0) totals[owner]+=army;
        if (armyMode && visible && !mountain && (army || owner>0)) {
            ctx.fillStyle='#f8f9fc'; ctx.font=`600 ${unit*.46}px sans-serif`;
            ctx.fillText(String(army),(x+.5)*unit,(y+(symbol ? .69 : .5))*unit);
        }
    }
    if (armyMode) {
        top.textContent = `当前可见兵力 · 红 ${totals[1]} · 蓝 ${totals[2]} · 中立 ${totals[0]}`;
        return;
    }
    if (!best) {top.textContent='当前没有隐藏候选格。';return;}
    // 次选备选框（Top-2 / Top-3）：在低置信或双峰竞争时标出，防止单框误导
    if (!data.known && peaks.length > 1) {
        const altColors = ['#93c5fd', '#d8b4fe'];
        for (let idx = 1; idx < peaks.length; idx++) {
            const alt = peaks[idx];
            const ratio = best.p > 0 ? alt.p / best.p : 0;
            if ((confLevel === 'low' && ratio >= 0.45) || (confLevel === 'mid' && idx === 1 && ratio >= 0.40)) {
                ctx.save();
                ctx.strokeStyle = altColors[idx - 1];
                ctx.lineWidth = 2;
                ctx.setLineDash([4, 3]);
                ctx.strokeRect(alt.x*unit+1.5, alt.y*unit+1.5, alt.w*unit-3, alt.h*unit-3);
                ctx.restore();
            }
        }
    }
    // 主候选框：低置信虚线、中置信细实线、高置信粗实线
    ctx.save();
    ctx.strokeStyle = confLevel === 'low' ? '#6ddbc7bb' : '#6ddbc7';
    ctx.lineWidth = confLevel === 'high' ? 3.2 : 2.2;
    if (confLevel === 'low') ctx.setLineDash([5, 3]);
    ctx.strokeRect(best.x*unit+1,best.y*unit+1,best.w*unit-2,best.h*unit-2);
    ctx.restore();
    if (Number.isInteger(data.truth)) {
        const x=Math.floor((data.truth%23)/size)*size, y=Math.floor(Math.floor(data.truth/23)/size)*size;
        ctx.strokeStyle='#ffbd69'; ctx.lineWidth=2.8;
        ctx.strokeRect(x*unit+4,y*unit+4,Math.min(size,data.width-x)*unit-8,Math.min(size,data.height-y)*unit-8);
    }
    const badgeInfo = data.known ? ['conf-high', '已见敌王']
        : confLevel === 'high' ? ['conf-high', '高度锁定']
        : confLevel === 'mid' ? ['conf-mid', '倾向锁定']
        : ['conf-low', '探索中·低置信'];
    const altText = (!data.known && peaks[1] && best.p > 0 && peaks[1].p / best.p >= 0.40)
        ? ` · #2 (${peaks[1].y+1},${peaks[1].x+1}) ${(100*peaks[1].p).toFixed(1)}%` : '';
    top.innerHTML = `<span class="badge ${badgeInfo[0]}">${badgeInfo[1]}</span>#1 (${best.y+1},${best.x+1}) <b>${(100*best.p).toFixed(1)}%</b>${altText} · 熵 ${entropy.toFixed(2)} bit${Number.isInteger(data.truth)?' · 橙框真王':''}`;
}

let panel=null,active=false,stream=null,lastTick=-1,request=null,lastResult=null,boardKey=null;
let nextConnectionCheck=0,checkingConnection=false;
let replaySession=null;
let extensionDetached=false, nextPredictionAttempt=0;
let autoUsername='', manualPause=false;
let queuedViews=[], latestView=null, appliedMode=null;
let lastBoardTick=null;
const MAX_PENDING_VIEWS=17;
const normalizeUsername = value => String(value??'').trim().toLowerCase();

chrome.storage.local.get({username:'z@@@@@c'}).then(({username})=>{
    autoUsername=normalizeUsername(username);
}).catch(()=>{});
chrome.storage.onChanged.addListener((changes, area)=>{
    if (area==='local' && changes.username) autoUsername=normalizeUsername(changes.username.newValue??'z@@@@@c');
});

async function askExtension(type, payload) {
    try {
        return await chrome.runtime.sendMessage({type,payload});
    } catch (error) {
        const message = String(error?.message || error);
        if (!chrome.runtime?.id || /extension context invalidated/i.test(message)) {
            extensionDetached = true;
            throw Error('扩展已更新。请在本局结束后刷新官网标签页。');
        }
        throw Error('扩展后台暂未响应，正在自动重连。');
    }
}

function liveBoard(data, view) {
    const attributes = {mountain:2,obstacle:6,city:3,general:4};
    return {...data,attributes:view.tiles.map(tile=>attributes[tile.type]||0),
        visible:view.tiles.map(tile=>tile.visible),
        owners:view.tiles.map(tile=>!tile.visible||tile.type==='mountain'?-1:tile.owner+1),
        signed_army:view.tiles.map(tile=>tile.army||0)};
}

async function prepareReplay(session) {
    panel.start.disabled = true;
    panel.status.textContent = '正在载入回放预测。首次需要下载并计算…';
    try {
        const reply = await askExtension('generals-live-replay',{game:session.game});
        if (replaySession!==session) return;
        const rows = reply?.data?.rows;
        if (!rows?.length) throw Error(reply?.error || '回放服务未返回预测。');
        panel.own.replaceChildren(...rows.map(row=>new Option(row.username?`${row.player} · ${row.username}`:row.player,row.player)));
        session.ready = true;
        panel.start.hidden = true;
        panel.status.textContent = '等待官网回放帧…';
    } catch(error) {
        if (replaySession===session) panel.status.textContent = error.message;
    } finally {
        if (replaySession===session) panel.start.disabled=false;
    }
}

async function pollReplay(game, counter) {
    if (replaySession?.game!==game) {
        stop(); boardKey=null;
        replaySession={game,ready:false,pending:false,requested:null,wanted:null};
        panel.own.replaceChildren(new Option('A 方','A'),new Option('B 方','B'));
        panel.start.textContent='载入预测'; panel.start.hidden=false; panel.start.disabled=false;
        panel.status.textContent='载入后跟随官网的回放进度。';
    }
    panel.controls.hidden=false;
    const session=replaySession;
    const tick=counter ? renderedTick(counter) : null;
    if (!session.ready||tick===null) return;
    const player=panel.own.value, key=player+':'+tick;
    session.wanted=key;
    if (session.pending||session.requested===key) return;
    session.pending=true;
    session.requested=key;
    try {
        const reply=await askExtension('generals-live-replay',{game,tick,player});
        if (replaySession!==session) return;
        if (session.wanted!==key) { session.requested=null; return; }
        if (!reply?.data) throw Error(reply?.error || '当前帧预测读取失败。');
        lastResult=reply.data; draw(panel,lastResult);
        const replayModel=lastResult.model_name ? ` · ${lastResult.model_name}` : '';
        panel.status.textContent = lastResult.tick===tick
            ? `回放 tick ${tick} · ${player} 方${replayModel}`
            : `官网 tick ${tick} · 最近帧 ${lastResult.tick}${replayModel}`;
    } catch(error) {
        if (replaySession===session && session.wanted===key) panel.status.textContent=error.message;
        else session.requested=null;
    } finally {session.pending=false;}
}

async function checkConnection() {
    if (extensionDetached || checkingConnection || Date.now() < nextConnectionCheck) return;
    checkingConnection = true;
    try {
        const reply = await askExtension('generals-live-health');
        const mName = reply?.data?.model_name ? `${reply.data.model_name} · ` : '';
        panel.connection.textContent = reply?.data
            ? `本机模型已连接 · ${mName}step ${reply.data.model_step}`
            : '本机模型未连接。请运行「启动实时找王.bat」。';
    } catch (error) {
        panel.connection.textContent = error.message;
    } finally {
        nextConnectionCheck = Date.now() + 5000;
        checkingConnection = false;
    }
}

function stop() {
    active=false;stream=null;lastTick=-1;lastResult=null;nextPredictionAttempt=0;
    queuedViews=[]; latestView=null; appliedMode=null;
    if (panel) {
        panel.start.textContent='开始';
        panel.own.disabled=false;
        panel.top.textContent='';
        panel.canvas.hidden=true;
        panel.canvas.getContext('2d').clearRect(0,0,panel.canvas.width,panel.canvas.height);
        panel.status.textContent='选择己方玩家后开始。';
    }
}

function startLive() {
    active=true;
    stream=crypto.randomUUID();
    panel.start.textContent='暂停';
    panel.own.disabled=true;
    panel.status.textContent='正在读取棋盘…';
}

function autoStart(scores) {
    if (active||manualPause||!autoUsername||extensionDetached) return;
    const matched = scores.filter(score=>normalizeUsername(score.label)===autoUsername);
    if (matched.length===1) {
        panel.own.value=matched[0].color;
        startLive();
    }
}

function showScores(scores) {
    const key = JSON.stringify(scores.map(({color,label})=>[color,label]).sort());
    if (key !== boardKey) {
        stop();
        manualPause=false;
        lastBoardTick=null;
        boardKey = key;
        panel.own.replaceChildren(new Option('选择己方玩家',''), ...scores.map(s=>new Option(s.label,s.color)));
    }
}

async function poll() {
    if (!panel) {
        if (!document.body) return;
        panel=makePanel();
        panel.start.onclick=()=>{
            if (replaySession) {void prepareReplay(replaySession);return;}
            if (active) {manualPause=true;stop();return;}
            if (!panel.own.value) {panel.status.textContent='请先选择己方玩家。';return;}
            manualPause=false;
            startLive();
        };
        panel.settings.onclick=async()=>{
            try {
                const reply=await askExtension('generals-live-options');
                if (!reply?.ok) throw Error(reply?.error || '无法打开设置。');
            } catch(error) {panel.status.textContent=error.message;}
        };
        panel.size.onchange=()=>{if (lastResult) draw(panel,lastResult);};
        panel.layer.onchange=()=>{if (lastResult) draw(panel,lastResult);};
        if (panel.scaleMode) panel.scaleMode.onchange=()=>{if (lastResult) draw(panel,lastResult);};
    }
    void checkConnection();
    const board = document.querySelector('#gameMap .game-map-table');
    const table = document.querySelector('#game-leaderboard');
    const counter = document.querySelector('#turn-counter');
    const playback = /^\/replays\/([A-Za-z0-9_-]{1,64})\/?$/.exec(location.pathname);
    if (playback) {await pollReplay(playback[1],counter);return;}
    if (replaySession) {
        replaySession=null; stop();
        panel.start.hidden=false; panel.start.disabled=false;
    }
    const replay = table?.rows[0]?.cells[0]?.textContent.trim()==='POV';
    if (replay || !board || !table || !counter) {
        if (active || boardKey !== null) {stop();boardKey=null;}
        panel.controls.hidden = true;
        if (replay) panel.status.textContent = '当前是回放或观战，等待自己的 1v1 对局。';
        else if (document.querySelector('#gameMap .game-map-canvas')) {
            panel.status.textContent = '当前棋盘使用新版 Canvas。在官网「设置 → 图形」中把「使用旧图形引擎」切到「旧版」。';
        } else panel.status.textContent = '扩展已加载，等待标准 1v1 对局。';
        return;
    }
    const scores=publicScores(table);
    if (scores.length!==2) {
        panel.controls.hidden = true;
        panel.status.textContent='等待双方计分板（请展开计分板）。';
        return;
    }
    panel.controls.hidden = false;
    showScores(scores);
    const tick=renderedTick(counter);
    if (tick===null) return;
    if (lastBoardTick!==null && tick<lastBoardTick) {stop();manualPause=false;}
    lastBoardTick=tick;
    autoStart(scores);
    if (!active||extensionDetached) return;
    if (!latestView||tick>latestView.tick) {
        try {
            latestView=readView(board,scores,panel.own.value,tick);
            queuedViews.push(latestView);
            if (queuedViews.length>MAX_PENDING_VIEWS) queuedViews.shift();
        } catch(error) {panel.status.textContent=error.message;}
    }
    if (!latestView||request||Date.now()<nextPredictionAttempt) return;
    const sentStream=stream;
    const mode = panel.inferMode?.value || 'auto';
    if (latestView.tick===lastTick && appliedMode===mode) return;
    const view=latestView;
    const history=queuedViews.filter(frame=>frame.tick<view.tick);
    request=askExtension('generals-live-predict',{stream,view,history,mode});
    try {
        const response=await request;
        if (!active||stream!==sentStream) return;
        if (!response?.data) throw Error(response?.error || '本机预测服务未响应。');
        lastResult=liveBoard(response.data,view);lastTick=lastResult.tick;
        appliedMode=mode;
        queuedViews=queuedViews.filter(frame=>frame.tick>lastTick);
        draw(panel,lastResult);
        const tag = lastResult.infer_tta > 1 ? `${lastResult.infer_tta}×TTA` : '1×';
        const tStr = lastResult.infer_temperature && lastResult.infer_temperature !== 1 ? ` T=${lastResult.infer_temperature}` : '';
        const moves=lastResult.inferred_moves;
        const actionStatus=moves?` · 历史 ${lastResult.history_events} · 推断 我 ${moves.own} / 敌 ${moves.enemy}`:'';
        const skipped=lastResult.skipped_ticks?` · 缺帧 ${lastResult.skipped_ticks}`:'';
        panel.status.textContent=`tick ${lastTick} · ${lastResult.model_name || 'Archive B'} · ${tag}${tStr}${actionStatus}${skipped}`;
    } catch(error) {
        if (active&&stream===sentStream) {
            panel.status.textContent=error.message;
            nextPredictionAttempt=Date.now()+750;
        }
    } finally {request=null;}
}

setInterval(poll,120);
