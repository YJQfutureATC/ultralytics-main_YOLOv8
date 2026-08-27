# Minimal Backend Example

这个目录是一个最小后端示例，用来把当前项目串成完整软件链路：

```text
6D 输出 -> MQTT pose topic -> 后端状态
确认报警 -> MQTT alert topic -> 后端报警状态
```

启动后端：

```bash
.venv-macos/bin/python -m backend.app --mqtt-host localhost --mqtt-port 1883
```

只检查 HTTP 后端是否能启动：

```bash
.venv-macos/bin/python -m backend.app --no-mqtt
```

可访问接口：

```text
http://127.0.0.1:8000/health
http://127.0.0.1:8000/pose/latest
http://127.0.0.1:8000/risk/latest
http://127.0.0.1:8000/alerts/latest
http://127.0.0.1:8000/alerts/history
```

默认订阅：

```text
aircraft/pose/6d
aircraft/risk/alert
```

第一版只保存在内存中，程序关闭后数据不会保留。后面需要长期记录时，再加数据库。
