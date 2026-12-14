"""Create answer media exclusively for a newly allocated, offline QEMU guest."""

from pathlib import Path
import secrets
import subprocess
import tempfile
from xml.etree import ElementTree


def answer(password, owner):
    attrs = ('processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" '
             'language="neutral" versionScope="nonSxS"')
    locale = ('<InputLocale>0804:00000804</InputLocale><SystemLocale>zh-CN</SystemLocale>'
              '<UILanguage>zh-CN</UILanguage><UserLocale>zh-CN</UserLocale>')
    return f"""<?xml version="1.0" encoding="utf-8"?>
<unattend xmlns="urn:schemas-microsoft-com:unattend" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
<settings pass="windowsPE">
<component name="Microsoft-Windows-International-Core-WinPE" {attrs}>
<SetupUILanguage><UILanguage>zh-CN</UILanguage></SetupUILanguage>{locale}
</component>
<component name="Microsoft-Windows-Setup" {attrs}>
<DiskConfiguration><Disk wcm:action="add">
<CreatePartitions>
<CreatePartition wcm:action="add"><Order>1</Order><Type>EFI</Type><Size>260</Size></CreatePartition>
<CreatePartition wcm:action="add"><Order>2</Order><Type>MSR</Type><Size>16</Size></CreatePartition>
<CreatePartition wcm:action="add"><Order>3</Order><Type>Primary</Type><Extend>true</Extend></CreatePartition>
</CreatePartitions><ModifyPartitions>
<ModifyPartition wcm:action="add"><Order>1</Order><PartitionID>1</PartitionID><Format>FAT32</Format></ModifyPartition>
<ModifyPartition wcm:action="add"><Order>2</Order><PartitionID>3</PartitionID><Format>NTFS</Format><Letter>C</Letter></ModifyPartition>
</ModifyPartitions><DiskID>0</DiskID><WillWipeDisk>true</WillWipeDisk>
</Disk><WillShowUI>OnError</WillShowUI></DiskConfiguration>
<ImageInstall><OSImage><Compact>true</Compact>
<InstallFrom><MetaData wcm:action="add"><Key>/IMAGE/INDEX</Key><Value>1</Value></MetaData></InstallFrom>
<InstallTo><DiskID>0</DiskID><PartitionID>3</PartitionID></InstallTo>
<WillShowUI>OnError</WillShowUI></OSImage></ImageInstall>
<UserData><AcceptEula>true</AcceptEula><FullName>Pisces</FullName></UserData>
</component></settings>
<settings pass="specialize"><component name="Microsoft-Windows-Shell-Setup" {attrs}>
<ComputerName>PiscesLab</ComputerName><TimeZone>China Standard Time</TimeZone>
</component></settings>
<settings pass="oobeSystem"><component name="Microsoft-Windows-International-Core" {attrs}>{locale}</component>
<component name="Microsoft-Windows-Shell-Setup" {attrs}>
<OOBE><HideEULAPage>true</HideEULAPage><HideOnlineAccountScreens>true</HideOnlineAccountScreens>
<HideWirelessSetupInOOBE>true</HideWirelessSetupInOOBE><ProtectYourPC>3</ProtectYourPC></OOBE>
<UserAccounts><LocalAccounts><LocalAccount wcm:action="add">
<Name>LabOwner</Name><Group>Administrators</Group>
<Password><Value>{owner}</Value><PlainText>true</PlainText></Password>
</LocalAccount><LocalAccount wcm:action="add">
<Name>Pisces</Name><Group>Users</Group>
<Password><Value>{password}</Value><PlainText>true</PlainText></Password>
</LocalAccount></LocalAccounts></UserAccounts>
<AutoLogon><Enabled>true</Enabled><Username>Pisces</Username><LogonCount>1</LogonCount>
<Password><Value>{password}</Value><PlainText>true</PlainText></Password></AutoLogon>
</component></settings></unattend>"""


def make_media(prefix, env):
    password = secrets.token_urlsafe(24) + "aZ9!"
    owner = secrets.token_urlsafe(24) + "aZ9!"
    xml = answer(password, owner)
    ElementTree.fromstring(xml)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        Path(tmp, "Autounattend.xml").write_text(xml, encoding="utf-8")
        subprocess.run([prefix/"bin/genisoimage", "-quiet", "-J", "-r", "-o", "setup.iso", tmp],
                       check=True, env=env)
    Path("owner-login").write_text(owner, encoding="utf-8")
    Path("local-login").write_text(password, encoding="utf-8")
