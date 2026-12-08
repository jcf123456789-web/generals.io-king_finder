const input = document.getElementById('username');
const status = document.getElementById('status');
const form = document.querySelector('form');

async function load() {
    const {username} = await chrome.storage.local.get({username:'z@@@@@c'});
    input.value = username;
}

form.addEventListener('submit',async event => {
    event.preventDefault();
    try {
        const username = input.value.trim();
        await chrome.storage.local.set({username});
        input.value = username;
        status.textContent = username ? `已保存。匹配到 ${username} 时自动开始。` : '已保存。改为手动选择。';
    } catch (error) {
        status.textContent = `保存失败：${error.message}`;
    }
});

load().catch(error => {status.textContent = `读取设置失败：${error.message}`;});
