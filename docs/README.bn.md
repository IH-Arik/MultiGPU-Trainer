# WiFi / LAN Multi-Node Distributed Training Setup (বাংলা গাইড)

এই প্রজেক্টটি ব্যবহার করে আপনি একই ওয়াইফাই বা লোকাল নেটওয়ার্কে থাকা দুটি উইন্ডোজ পিসি (যেমন: আপনার মূল পিসি এবং ল্যাপটপ) একসাথে কানেক্ট করে PyTorch দিয়ে ডিস্ট্রিবিউটেড মডেল ট্রেন করতে পারবেন।

> **English Documentation:** Full GUI documentation and features are available in [README.md](../README.md).

---

## ধাপ ১: আইপি অ্যাড্রেস এবং ফায়ারওয়াল সেটআপ

১. **আইপি অ্যাড্রেস জানা:**
   - আপনার মূল পিসি (Master PC) এবং ল্যাপটপ উভয়ের কমান্ড প্রম্পট (CMD) খুলে `ipconfig` লিখুন এবং `IPv4 Address` নোট করুন (ধরুন মাস্টার পিসির আইপি `192.168.1.100`)।

২. **ফায়ারওয়াল পোর্ট ওপেন করা (Windows Firewall):**
   উইন্ডোজ ফায়ারওয়াল সাধারণত নেটওয়ার্কের মাধ্যমে কানেকশন ব্লক করে দেয়। তাই পিসি এবং ল্যাপটপ উভয় জায়গায় **Port 29500** (DDP) এবং **Port 29600** (GUI Stats) ওপেন করতে হবে।
   - Windows Search-এ **"Windows Defender Firewall with Advanced Security"** লিখে ওপেন করুন।
   - বাম পাশের মেনু থেকে **Inbound Rules**-এ ক্লিক করুন।
   - ডান পাশের মেনু থেকে **New Rule...**-এ ক্লিক করুন।
   - **Rule Type:** Select *Port* -> Next.
   - **Protocol and Ports:** Select *TCP*, এবং *Specific local ports*-এ লিখুন `29500, 29600` -> Next.
   - **Action:** Select *Allow the connection* -> Next.
   - **Profile:** সব টিক দিয়ে দিন -> Next.
   - **Name:** লিখুন `PyTorch DDP & Trainer GUI` -> Finish.

---

## ধাপ ২: নেটওয়ার্ক টেস্ট (Connection Test)

সবকিছু ঠিকমতো কাজ করছে কিনা তা পরীক্ষা করতে `ping_test.py` স্ক্রিপ্টটি রান করুন।

১. **আপনার মূল পিসিতে (Master PC) রান করুন:**
   ```bash
   python examples/ping_test.py --mode master --port 29500
   ```

২. **আপনার ল্যাপটপে (Worker / Laptop) রান করুন:**
   ```bash
   python examples/ping_test.py --mode laptop --ip 192.168.1.100 --port 29500
   ```

**সাফল্য:** ল্যাপটপে `Connection SUCCESSFUL!` মেসেজ এলে নেটওয়ার্ক কানেকশন সম্পূর্ণ ঠিক আছে।

---

## ধাপ ৩: GUI বা CLI দিয়ে ডিস্ট্রিবিউটেড ট্রেনিং রান করা

### GUI দিয়ে (সহজ পদ্ধতি):
উভয় পিসিতে `python run.py` (অথবা `MultiGPUTrainer.exe`) ওপেন করুন, মাস্টার পিসিতে `Rank 0` এবং ল্যাপটপে `Rank 1` সিলেক্ট করে Master IP বসিয়ে **Start** চাপুন।

### CLI ডেমো স্ক্রিপ্ট দিয়ে:
১. **মূল পিসিতে (Master PC - Rank 0):**
   ```bash
   python examples/ddp_train_wifi.py --rank 0 --world_size 2 --master_ip 192.168.1.100 --master_port 29500 --gloo_ifname "Ethernet"
   ```

২. **ল্যাপটপে (Worker - Rank 1):**
   ```bash
   python examples/ddp_train_wifi.py --rank 1 --world_size 2 --master_ip 192.168.1.100 --master_port 29500 --gloo_ifname "Wi-Fi"
   ```

### গুরুত্বপূর্ণ টিপস:
- **Windows / WSL2-এর জন্য Gloo:** ডিস্ট্রিবিউটেড ট্রেনিংয়ের জন্য `gloo` ব্যাকএন্ড ব্যবহার করা হয়েছে।
- **ইন্টারফেস ভেরিফিকেশন:** `ipconfig` (Windows) বা `ip a` (WSL2) রান করে আপনার নেটওয়ার্ক অ্যাডাপ্টারের সঠিক নাম (`eth0`, `Ethernet`, `Wi-Fi` ইত্যাদি) নিশ্চিত করুন।
- **লাইব্রেরি সিঙ্ক:** নিশ্চিত করুন উভয় ডিভাইসেই একই PyTorch ভার্সন ইনস্টল করা আছে।
