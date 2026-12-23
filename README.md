# dnn-reciever-

This repository is an extension of the 4x oversampled code: the DNN demodulator is added on top of the existing 4x oversampled receiver chain.

this is a code for 4x oversampled recivers which has a dnn demodulator and performed on urspb210. 

## Run commands

Commands used to build and run the DeepDeMod-NR experiments on the OpenAirInterface (OAI) UE with USRP radios.

## 1. Build the UE (baseline OAI)

```bash
cd ~
cd oai/openairinterface5g/cmake_targets
./build_oai --UE -w USRP
cd ran_build/build
sudo ./nr-uesoftmodem -C 3609120000 -r 51 --numerology 1 --ssb 234
```

## 2. Build changes for the modified UE (oaiOS_dnn_post_fft)

```bash
cd ~/oaiOS_dnn_post_fft/cmake_targets/ran_build/build
sudo ./nr-uesoftmodem -O ue.conf -C 3604800000 -r 24 --numerology 1 --ssb 24 -A -60
```

## 3. Live runs (MCS 16)

**Check nothing is running**

```bash
cd ~/deepdemod_tools_2 && ./chain_status.sh
```

**DeepDeMod-NR (mcs = 9/16/27)**

```bash
# terminal 1
cd ~/deepdemod_tools_2 && CFG=mcs16 ./run_server.sh ddm
# terminal 2, once terminal 1 shows "waiting for the UE"
cd ~/deepdemod_tools_2 && CFG=mcs16 ./run_ue.sh dnn
# terminal 3, once the UE has attached
sudo ping -I oaitun_ue1 -i 0.05 -s 1400 -c 3000 192.168.70.135
```

When the ping finishes, Ctrl-C terminal 2 (UE), then terminal 1 (server).

**OAI baseline (no server)**

```bash
# terminal 2
cd ~/deepdemod_tools_2 && CFG=mcs16 ./run_ue.sh oai4x
# terminal 3, once the UE has attached
sudo ping -I oaitun_ue1 -i 0.05 -s 1400 -c 3000 192.168.70.135
```

When the ping finishes, Ctrl-C the UE.

**Compare the two runs**

```bash
cd ~/deepdemod_tools_2 && python3 compare_live.py ~/deepdemod_runs_2/live/mcs16
```

Record the ping summary from both runs.

## 4. 5G-only setup (disconnects the other networks)

These commands change the machine's network configuration. Run them yourself and reconnect afterwards.

```bash
nmcli device disconnect eno2
nmcli device disconnect wlp1s0
nmcli device disconnect enxbe3af2b6059f
sudo ip route replace default dev oaitun_ue1
sudo resolvectl dns oaitun_ue1 8.8.8.8 1.1.1.1
sudo resolvectl domain oaitun_ue1 '~.'
sudo ip link set oaitun_ue1 mtu 1400
```

**Reconnect the networks**

```bash
nmcli device connect eno2
nmcli device connect wlp1s0
nmcli device connect enxbe3af2b6059f
```
