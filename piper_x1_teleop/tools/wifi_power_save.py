"""Read/temporarily disable Linux Wi-Fi power saving without reconnecting.

Uses stable nl80211 UAPI constants from linux/nl80211.h. No third-party modules,
profile changes, or network restarts. Setting requires CAP_NET_ADMIN (sudo).
"""
import argparse
import socket
import struct


def attribute(kind, payload):
    size = 4+len(payload)
    return struct.pack('=HH', size, kind)+payload+b'\0'*((-size)%4)


class Netlink:
    def __init__(self):
        self.sock=socket.socket(socket.AF_NETLINK,socket.SOCK_RAW,16)
        self.sock.bind((0,0));self.sock.settimeout(2)
        self.sequence=0

    def close(self):self.sock.close()

    def query(self,family,command,attrs,ack=False):
        self.sequence+=1
        body=struct.pack('=BBH',command,1,0)+attrs
        header=struct.pack('=IHHII',16+len(body),family,1|(4 if ack else 0),self.sequence,0)
        self.sock.sendto(header+body,(0,0))
        while True:
            packet=self.sock.recv(65535);cursor=0
            while cursor+16<=len(packet):
                length,kind,flags,sequence,pid=struct.unpack('=IHHII',packet[cursor:cursor+16])
                if length<16 or cursor+length>len(packet):raise RuntimeError('invalid netlink response')
                message=packet[cursor:cursor+length];cursor+=(length+3)&~3
                if sequence!=self.sequence:continue
                if kind==2:
                    error=struct.unpack('=i',message[16:20])[0]
                    if error:raise OSError(-error,'nl80211 request failed; disabling requires administrator privileges')
                    return {}
                result={};pos=20
                while pos+4<=length:
                    size,t=struct.unpack('=HH',message[pos:pos+4])
                    if size<4 or pos+size>length:raise RuntimeError('invalid netlink attribute')
                    result[t&0x3fff]=message[pos+4:pos+size];pos+=(size+3)&~3
                return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface',required=True)
    parser.add_argument('--disable',action='store_true',help='temporarily disable power saving; requires sudo')
    args=parser.parse_args()
    index=socket.if_nametoindex(args.interface)
    net=Netlink()
    try:
        # CTRL_CMD_GETFAMILY=3, CTRL_ATTR_FAMILY_NAME=2, FAMILY_ID=1.
        family=struct.unpack('=H',net.query(16,3,attribute(2,b'nl80211\0'))[1])[0]
        interface=attribute(3,struct.pack('=I',index))
        before=struct.unpack('=I',net.query(family,62,interface)[93])[0]
        if args.disable:
            net.query(family,61,interface+attribute(93,struct.pack('=I',0)),ack=True)
        after=struct.unpack('=I',net.query(family,62,interface)[93])[0]
        print(f'{args.interface}: power_save {before} -> {after} (0=off, 1=on)')
        if args.disable and after!=0:raise RuntimeError('driver did not disable power saving')
    finally:net.close()


if __name__=='__main__':main()
