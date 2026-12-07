import socket
import sys
import argparse

def run_server(port=29500):
    # Bind to all interfaces to listen for incoming connections
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(('0.0.0.0', port))
        s.listen(1)
        print(f"[MASTER] Listening for connections on port {port}...")
        print("[MASTER] Please run the client command on your Laptop now.")
        conn, addr = s.accept()
        print(f"[MASTER] Connected successfully by client from: {addr}")
        conn.sendall(b"Hello from Master PC!")
        conn.close()
    except Exception as e:
        print(f"[ERROR] Failed to start server: {e}")
        print("[TIP] Ensure Windows Firewall allows traffic on this port, or run terminal as Administrator.")
    finally:
        s.close()

def run_client(master_ip, port=29500):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    print(f"[LAPTOP] Attempting to connect to Master PC at {master_ip}:{port}...")
    try:
        s.connect((master_ip, port))
        data = s.recv(1024)
        print(f"[LAPTOP] Connection SUCCESSFUL! Message received: {data.decode()}")
    except Exception as e:
        print(f"[ERROR] Connection failed: {e}")
        print("[TIP] Double-check that:")
        print("  1. The Master PC is running the server (ping_test.py --mode master)")
        print("  2. The IP address is correct.")
        print("  3. Windows Firewall is not blocking port 29500 on either machine.")
    finally:
        s.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test network connectivity between PC and Laptop on port 29500.")
    parser.add_argument("--mode", choices=["master", "laptop"], required=True, help="Run as master (server) or laptop (client)")
    parser.add_argument("--ip", default="192.168.1.100", help="IP address of the Master PC (only needed for laptop mode)")
    parser.add_argument("--port", type=int, default=29500, help="Port to use (default: 29500)")
    
    args = parser.parse_args()
    
    if args.mode == "master":
        run_server(args.port)
    else:
        run_client(args.ip, args.port)
