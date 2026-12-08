chrome.runtime.onMessage.addListener((message, sender, reply) => {
    if (!/^https:\/\/(www\.)?generals\.io\//.test(sender.url || '')) return false;
    if (message.type === 'generals-live-options') {
        chrome.runtime.openOptionsPage().then(() => reply({ok:true}),error => reply({error:error.message}));
        return true;
    }
    if (!['generals-live-predict','generals-live-health','generals-live-replay'].includes(message.type)) return false;

    const health = message.type === 'generals-live-health';
    const replay = message.type === 'generals-live-replay';
    const loading = replay && !Number.isInteger(message.payload?.tick);
    const options = health ? {} : {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(message.payload),
    };
    fetch('http://127.0.0.1:8768/' + (health ? 'health' : replay ? 'replay' : 'predict'), {
        ...options, signal: AbortSignal.timeout(loading ? 325000 : 8000),
    }).then(async response => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || `预测服务返回 ${response.status}`);
        reply({data});
    }).catch(error => reply({error: error.message === 'Failed to fetch'
        ? '本机预测服务未连接（8768）。' : error.message}));
    return true;
});
