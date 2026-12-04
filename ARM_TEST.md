# Project A 視覺抓取與 ROS 2 v1

`arm_node.py` 接收 `/project_a/arm/v1/command` 與 `/control` 的 String JSON，並發布 `/event` 與 `/state`。所有物品都用同一個 `pick` API。請求的 `object_id` 選擇物品設定，`source_location` 選擇相機範圍。每筆命令抓取一件物品並保持夾持。`place` 放下指定的持有物，`handover` 在一筆任務內取放。`home` 需空爪。

| 物品 | `object_id` | 示範來源 |
| --- | --- | --- |
| 筆 | `P01` | `A` |
| 橡皮擦 | `E01` | `A` |
| 尺 | `R01` | `B` |
| 計算機 | `CAL01` | `C` |

## 第一條驗收用假 JSON

### Jarvis 的工具呼叫和手臂命令

GitHub 的 `feature/live-dialogue-monitor`（`62870bd`）讓 LLM 呼叫 `inventory` 查詢，或用 `workbench_action` 提出物品動作。Chat 先呼叫 ROS 的 `/project_a/workbench/inventory`。Inventory 找到物品 ID、來源和目的地後，該版本的 `v1_sim` 派送器把搬運逐件包成 `handover`。舊版後端另外使用 `/project_a/arm/command` 上的 `place_object` 或 `return_object`。

ROS 2 v1 手臂用同一個 `/project_a/arm/v1/command` 收 JSON。只要夾起保持，用 `pick`、`object_id`、`source_location`。已持物要放下時，用 `place`、`object_id`、`target_location`。完整取放用 `handover` 與兩個位置欄位。橡皮擦示範檔 `pick_eraser.tm.json` 可由 `arm_call.py --json` 直接送；發送器補上當次的 `request_id` 和 `sent_at`。

在本目錄開兩個終端，兩邊都執行：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=109 ROS_LOCALHOST_ONLY=1
```

終端一執行：

```bash
python3 arm_node.py --vision-demo --overlay /tmp/project-a-pick-overlay.png
```

終端二依序執行：

```bash
python3 arm_call.py pick P01 A
python3 arm_call.py place P01 '工作檯桌面'
python3 arm_call.py pick E01 A
python3 arm_call.py place E01 '左交付區'
python3 arm_call.py pick R01 B
python3 arm_call.py place R01 '前交付區'
python3 arm_call.py pick CAL01 C
```

`pick_pen.demo.json` 是簡化的測試輸入 `{"action":"pick","object":"pen","source_location":"A"}`。發送器把它轉成 v1，將 `pen` 對應成 `P01`。`pick_pen.tm.json` 提供同一動作的 v1 請求，可由操作員手動送給 TM 實機節點。發送器自動補入檔案省略的 `request_id` 與 `sent_at`。直接發布到 v1 Topic 時需提供這兩個欄位，重送原請求時沿用原始內容。

```json
{
  "schema_version": "1.0",
  "request_id": "example-pick",
  "command": "pick",
  "sent_at": 1795392000.0,
  "timeout_sec": 60,
  "user_id": "U_A",
  "object_id": "P01",
  "source_location": "A"
}
```

`object_found` 會帶偵測框、抓取中心、像素主軸、TM 座標與影像 ID。第一筆 `task_completed` 應為 `SUCCEEDED`、`held_object: "P01"`、`object_location: "GRIPPER"`。放置成功後 `held_object` 為 `null`，位置是 `工作檯桌面`。離線示範用教室背景合成物品，注入 Gemini 格式的偵測框，實際執行 OpenCV 與教室校正。事件標示 `simulated: true`、`physical_completion: false`。

測一筆完整取放前，重啟示範節點使 P01 回到 A，再送：

```bash
python3 arm_call.py handover P01 A '工作檯桌面'
```

在另一終端可監看 ROS 事件與停止。取消需要活動中的 request ID。

```bash
ros2 topic echo /project_a/arm/v1/event
ros2 topic echo /project_a/arm/v1/state --qos-durability transient_local
python3 arm_call.py cancel <request_id>
python3 arm_call.py emergency_stop
python3 arm_call.py reset_stop
python3 arm_call.py reset_fault
```

## 現場相機預覽與操作員啟用

### 橡皮擦 E01

`pick_eraser.tm.json` 是可以給 `arm_call.py` 的 v1 測試檔。收到 E01，節點會自動以 `eraser` 問 Gemini，並使用橡皮擦的 OpenCV 形狀條件與抓取設定。用 `--vision-demo` 啟動後，可用 `python3 arm_call.py --json pick_eraser.tm.json` 重跑假手臂驗收。上一筆若仍持物，先放下或重新啟動示範。

`arm_vision.eraser.local.json` 已帶入課堂 UI 成功那次的待命點與接近、抓取高度。把課堂 UI 終端的 `Selected ROI: (x, y, width, height)` 換成 `[x, y, x + width, y + height]`，填到 `sources.A.roi_px`。關閉課堂 UI 後，讓自動節點取得相機，再用下列方式確認實拍框、中心與物品方向。實拍預覽可先將機座 XY 邊界及夾爪角度留空，啟用實機前需完成量測。

```bash
python3 arm_node.py --vision-config arm_vision.eraser.local.json --overlay /tmp/eraser-preview.png
```

用同一 ROS domain 的另一個終端送 `python3 arm_call.py --json pick_eraser.tm.json`，在 `object_found` 檢查 `label: "eraser"`、抓取中心和姿態。實機驗收改用同一份設定加 `--enable-motion`，送檔時加 `--require-real`。配置時確認 A 區有登記的橡皮擦 E01、實機夾持訊號可辨認這一件物品。

### 共用物品設定與實機啟用

`arm_vision.local.json` 現在共用 A 區的筆和橡皮擦設定。`arm_vision.example.json` 另有尺、計算機及 B/C 區範本。要加入物品，在 `objects` 用 Inventory 的 ID 建一筆，填 `label`、`min_aspect`（輪廓長邊除以短邊的下限）與實測抓取參數。把物品和實際來源登記到 `tm.initial_objects`，並確認 SQLite 的來源相符。每個來源在 `sources` 設定相機範圍及機座 XY 邊界。

背景與校正路徑相對於設定檔。相機使用 640×480，`camera_device` 預設為課堂的 0。Gemini 憑證從 `GEMINI_API_KEY` 或 `GOOGLE_API_KEY` 讀取。

| 欄位 | 現場需要確認的資料 |
| --- | --- |
| `background`、`calibration`、`sources.A` | 當前相機固定姿態、同場空背景、A 區像素範圍，以及校正後的機座 XY 範圍 |
| `objects`、`pick_yaw_limits_deg` | 確認各物品的平面高度、接觸高度、接近高度、工具朝向和物品主軸到夾爪的角度偏移 |
| `home`、`destinations` | 教導待命點和空的工作檯放置位，實測動作全程的可達性、全臂掃掠和障礙間隙 |
| `gripper_output`、`grasp_input`、`placed_input` | 開關腳位及有效電位、可確認持筆的輸入、可確認物品放妥的輸入 |
| `velocity`、`ptp_velocity`、`acc_time_ms` | 依當前 TM driver 確認速度與加速時間，測試到點回饋、停止回饋及外部防護狀態 |

先實測相機定位。省略 `--enable-motion` 時只以假 TM 執行：

```bash
python3 arm_node.py --vision-config arm_vision.local.json --overlay /tmp/project-a-pen-overlay.png
```

正式啟用時，先建置 Jarvis 工作區。測試需以 SQLite 副本執行，P01 記錄應為 A。以下設定測試分支實機回執，原有 3D 模擬仍用既有 `chat_demo.py`。

```bash
cd /home/group2/TM-LLM-Robot
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select workbench_interfaces project_a_llm
source install/setup.bash
export PROJECT_A_DB=/absolute/path/to/verified-test-copy.sqlite3
ros2 run project_a_llm state --ros-args -p arm_tracking:=true -p arm_backend:=v1_real
```

在手臂終端使用與 State、Jarvis、已運作的 TM driver 相同的 ROS domain 和網路設定。教室上次 TM2 driver 設定是 domain 20、`ROS_LOCALHOST_ONLY=0`。同一 domain 只啟動一個 v1 伺服器。完成量測和試走後，由操作員在配置中填 `operator_verified: true` 並啟用。

```bash
source /opt/ros/humble/setup.bash
source tm2_driver_ws/install/setup.bash
source /home/group2/TM-LLM-Robot/install/setup.bash
python3 arm_node.py --vision-config arm_vision.local.json --enable-motion
```

第一輪可把一支筆放到已核對的 A 區，從檔案送出 `pick`。 `--require-real` 會先檢查實機節點。等待實機終態顯示 `physical_completion: true` 和 `held_object: "P01"`。桌面放置點與回饋設定完成後，再測 place。

```bash
python3 arm_call.py --json pick_pen.tm.json --require-real
python3 arm_call.py place P01 '工作檯桌面' --require-real
```

Jarvis 在同一 domain 以 `ros2 run project_a_llm chat` 啟動。一般「把筆拿到桌面」由 Inventory 解出 P01、A 與桌面，Jarvis 送 `handover`。明確「只夾起筆，先保持夾持」送 `pick`。持物時「把筆放到工作檯桌面」送 `place`。測下一輪取放前須讓實物和 SQLite 的 P01 來源重新一致。

實機開始動作前，State 必須核對同一筆 accepted 請求和權威來源位置。到點、夾持、放置及受控停止以 TM 回饋判斷。軟體 `emergency_stop` 經 `/set_event` 請求受控停止，現場另有獨立硬體急停。`reset_stop`、`reset_fault` 需要穩定的待命點、可用的控制器及一致的持物訊號。位置不確定時，先人工核對實物、夾爪與資料庫，再重啟。

這台 TM2 的資料表未輸出 `Safeguard_A`。橡皮擦設定選用 `safeguard_source: "modbus_sf3"`，沿用上一版直接從控制箱唯讀檢查 SF3。此模式需要經核對的 `sfg_host`。任一 SF3 觸發、讀取失敗、急停、暫停或控制器故障都會阻止動作。啟用前由現場操作員確認控制箱的 SF3 訊號與設備狀態。

單獨抓取可設定 `tm.park_after_pick: false`，讓 TM 在抬升點保持夾持。此時開始下一筆搬運前，需要另外確認離開抬升點的路徑。

### 放置已夾住的物品到工作檯

同一組 ROS 2 v1 介面可送 `command: "place"`、`object_id` 及 `target_location`。使用 `arm_place.local.json` 時，目的地為 `A` 或 `B`。若抓取節點已關閉，`--place-config` 可接手已夾住的物品，使用庫存授權、即時 TM 姿態和持物感測器核對起始狀態。

`arm_place.local.json` 記錄上次實機測試留下的 E01 持物姿態、待命點及 A/B 各一個 `drop` 姿態。座標格式為機座的 `[X, Y, Z, Rx, Ry, Rz]`（mm / deg）。啟用前核對 `tm.resume_held` 仍符合現場和 SQLite 的 `GRIPPER` 記錄，並填入各投放區的 `placed_input`。TM 從持物姿態經待命點到投放點，到點且靜止後原地開爪，再回待命點。確認路徑與投放位置後，才設定 `tm.operator_verified`。接觸式放置站點可用 `approach` 和 `contact` 設定。

`place` 與 `handover` 從待命點進入放置路徑時，指定姿態和 TM 回報的 TCP X 均不得超過 `tm.home[0]`。教室當前上限為 406 mm，A（左）投放點 X 為 332 mm，B（右）為 140 mm。取物及從取物點回待命點沿用取物流程。投放路徑以直線先到投放點上方的待命高度，再垂直下降、開爪及抬升，最後直線退出至待命姿態內側 2 mm。可用 `tm.placement_transit_velocity` 設定直線搬運速度（m/s），預設沿用 `tm.velocity`。越界回報會使動作失敗並對尚在執行的移動請求受控停止。此限制量測的是 TCP，場地仍須核對各連桿和持物的掃掠間隙。

使用 TM driver 和 State 的同一個 ROS domain。在節點上線後再送命令。

```bash
python3 arm_node.py --place-config arm_place.local.json --enable-motion
```

```bash
python3 arm_call.py --json place_eraser.tm.json --require-real
```

上面的 JSON 以 `B` 為目標。選擇 `A` 時，將 `target_location` 改為 `A`。兩個投放點的 `Rz` 都是 `+90°`。

成功時 `place_completed` 會帶 `verified: true`，終態是 `SUCCEEDED`、`held_object: null`、`physical_completion: true`。SQLite 在收到核實的放置事件後更新物品位置。工作檯占用會中止放置，夾爪會保持夾持。

舊固定點入口 `arm_node.py --real-config` 已退出執行流程。 `robot_controller.py`、`arm_locations.local.json` 和 `test_motion.py`／`test_gripper.py` 是上一版的控制程式與獨立測試。新流程從 `arm_vision.local.json` 讀取現場資料。

## 歸還取物區的工具

`retrieve` 接收 `object_id` 和共用的 v1 欄位。它先查 Inventory，取出工具的 `home_location`，再用同一個 `request_id` 執行 `handover`。來源固定為現有 Inventory 的 `工作檯桌面`，用來代表新增的歸還區。工具須先由 Inventory 登記在該處。手臂透過歸還相機確認攝影範圍內有唯一目標，並在放置確認後由 State 寫回 SQLite。放置段適用 Home X 上限。

從歸還區取物時，手臂在 Home 的 XYZ 先轉到 Rz −5°，重新取像後才前往歸還區。移往歸還區、取物及返回 Home 的 XYZ 這一段採 Cartesian 直線，並限制 TCP Rz 在 **−180° 至 0°**。回到 Home 的 XYZ 後才轉回原本的 +90° 待命方向。若受限段的回饋越界，程式中止任務並對執行中的移動發出受控停止。正式試走仍須確認待命點轉向，以及夾爪、持物與各連桿到牆面的間隙。

```bash
python3 arm_node.py --vision-config arm_vision.retrieve.local.json --overlay /tmp/retrieve-preview.png
python3 arm_call.py --json retrieve_eraser.tm.json
```

上例在兩個終端使用同一個 ROS domain，並需要同一 domain 的 Inventory 服務和 Gemini 憑證。預覽使用假手臂，請以測試資料庫把橡皮擦 `E01` 登記在 `工作檯桌面`，並設定它的預設儲位。也可以用 `python3 arm_call.py retrieve E01`。直接發送 ROS JSON 時另外提供 `request_id` 和 `sent_at`。手臂發出的 `accepted` 事件中，`requested_command` 是 `retrieve`，`request` 是供 State 追蹤的 `handover`。

兩個相機各使用自己的校正檔、空背景、取物區及物品抓取參數。歸還區的 `workspace_corners_mm` 依外框順序保存現場量測的四個機座 XYZ 角點。相機用 `roi_px` 找物品，再以四角形檢查抓取中心和長軸兩端。歸還區配置用四角 Z 的中位數 206 mm 做視覺投影。橡皮擦已填入接近 Z 250 mm、抓取 Z 207 mm，並沿用原橡皮擦的夾爪朝向設定供試走確認。啟用實機前，請核對相機視線、投影位置、牆面間隙和儲位放置回饋。其他物品各自補齊抓取參數。

## 驗證紀錄

- 本機通過教室相機 640×480 讀取、離線筆框與姿態計算、假 JSON 的 ROS pick／place／home。
- Jarvis 原 3D 模擬的 ROS smoke 通過交付區、SQLite 更新、停止／復歸、重播和舊入口相容測試。
- `tests/classroom_arm_smoke.py` 在隔離 domain 和 SQLite 副本中使用假 TM driver 及固定的模型工具輸出，驗證 pick、place、handover、實機回執分流、停止保持夾持、復歸與資料庫來源衝突拒動。
- Gemini 線上推論、真實 Qwen 對話和 TM 實體動作仍待教室設定與實機驗收。
