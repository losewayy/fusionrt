package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	ole           = windows.NewLazySystemDLL("ole32.dll")
	user          = windows.NewLazySystemDLL("user32.dll")
	shell         = windows.NewLazySystemDLL("shell32.dll")
	errPickerBusy = errors.New("a file dialog is already open")
)

func startWorker(cmd *exec.Cmd) (func(), error) {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return nil, err
	}
	closeJob := func() { windows.CloseHandle(job) }
	limits := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err = windows.SetInformationJobObject(job, windows.JobObjectExtendedLimitInformation, uintptr(unsafe.Pointer(&limits)), uint32(unsafe.Sizeof(limits))); err != nil {
		closeJob()
		return nil, err
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: windows.CREATE_NO_WINDOW}
	if err = cmd.Start(); err != nil {
		closeJob()
		return nil, err
	}
	p, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, uint32(cmd.Process.Pid))
	if err == nil {
		err = windows.AssignProcessToJobObject(job, p)
		windows.CloseHandle(p)
	}
	if err != nil {
		closeJob()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, err
	}
	return closeJob, nil
}

func openBrowser(url string) error {
	action, _ := windows.UTF16PtrFromString("open")
	caption, _ := windows.UTF16PtrFromString(url)
	r, _, _ := shell.NewProc("ShellExecuteW").Call(0, uintptr(unsafe.Pointer(action)), uintptr(unsafe.Pointer(caption)), 0, 0, 1)
	if r <= 32 {
		return fmt.Errorf("open browser: ShellExecuteW returned %d", r)
	}
	return nil
}

func reportStartupError(err error) {
	title, _ := windows.UTF16PtrFromString("FusionRT")
	message, _ := windows.UTF16PtrFromString(err.Error())
	user.NewProc("MessageBoxW").Call(0, uintptr(unsafe.Pointer(message)), uintptr(unsafe.Pointer(title)), 0x10)
}

func canonicalPath(path string) string {
	file, err := os.Open(path)
	if err != nil {
		return path
	}
	defer file.Close()
	buffer := make([]uint16, 512)
	for {
		count, err := windows.GetFinalPathNameByHandle(windows.Handle(file.Fd()), &buffer[0], uint32(len(buffer)), 0)
		if err != nil || count == 0 || count > 32768 {
			return path
		}
		if count >= uint32(len(buffer)) {
			buffer = make([]uint16, count+1)
			continue
		}
		resolved := windows.UTF16ToString(buffer[:count])
		if strings.HasPrefix(resolved, "\\\\?\\UNC\\") {
			return "\\\\" + strings.TrimPrefix(resolved, "\\\\?\\UNC\\")
		}
		return strings.TrimPrefix(resolved, "\\\\?\\")
	}
}

type comObject struct{ vtable *[32]uintptr }

func (o *comObject) call(method int, args ...uintptr) uint32 {
	r, _, _ := syscall.SyscallN(o.vtable[method], append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)...)
	return uint32(r)
}

func comError(method string, result uint32) error {
	if result&0x80000000 != 0 {
		return fmt.Errorf("%s: HRESULT 0x%08X", method, result)
	}
	return nil
}

func pickPath(kind string) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	initialized, _, _ := ole.NewProc("CoInitializeEx").Call(0, 2|4)
	if err := comError("CoInitializeEx", uint32(initialized)); err != nil {
		return "", err
	}
	defer ole.NewProc("CoUninitialize").Call()
	clsid, _ := windows.GUIDFromString("{DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7}")
	iid, _ := windows.GUIDFromString("{D57C7288-D4AD-4768-BE02-9D969532D960}")
	var dialog *comObject
	created, _, _ := ole.NewProc("CoCreateInstance").Call(uintptr(unsafe.Pointer(&clsid)), 0, 1,
		uintptr(unsafe.Pointer(&iid)), uintptr(unsafe.Pointer(&dialog)))
	if err := comError("Create file dialog", uint32(created)); err != nil {
		return "", err
	}
	defer dialog.call(2) // IUnknown::Release

	// IFileDialog::SetOptions, including FOS_FORCEFILESYSTEM and existence checks.
	flags := uintptr(0x40 | 0x800 | 0x1000)
	if kind == "directory" {
		flags |= 0x20 // FOS_PICKFOLDERS
	}
	if err := comError("Set dialog options", dialog.call(9, flags)); err != nil {
		return "", err
	}
	var filter struct{ name, pattern *uint16 }
	if kind != "directory" {
		label, pattern := "Model weights", "*.gguf;*.safetensors;*.safetensors.index.json"
		if kind == "profile" {
			label, pattern = "Hardware profile", "*.json"
		}
		filter.name, _ = windows.UTF16PtrFromString(label)
		filter.pattern, _ = windows.UTF16PtrFromString(pattern)
		filtered, _, _ := syscall.SyscallN(dialog.vtable[4], uintptr(unsafe.Pointer(dialog)), 1, uintptr(unsafe.Pointer(&filter)))
		if err := comError("Set dialog filters", uint32(filtered)); err != nil {
			return "", err
		}
	}
	owner, _, _ := user.NewProc("GetForegroundWindow").Call()
	shown := dialog.call(3, owner) // IModalWindow::Show
	runtime.KeepAlive(filter)
	if shown == 0x800704C7 {
		return "", nil
	}
	if err := comError("Show file dialog", shown); err != nil {
		return "", err
	}
	var item *comObject
	selected, _, _ := syscall.SyscallN(dialog.vtable[20], uintptr(unsafe.Pointer(dialog)), uintptr(unsafe.Pointer(&item)))
	if err := comError("Get selected item", uint32(selected)); err != nil {
		return "", err
	}
	defer item.call(2)
	var result *uint16
	// IShellItem::GetDisplayName with SIGDN_FILESYSPATH.
	path, _, _ := syscall.SyscallN(item.vtable[5], uintptr(unsafe.Pointer(item)), 0x80058000, uintptr(unsafe.Pointer(&result)))
	if err := comError("Get file path", uint32(path)); err != nil {
		return "", err
	}
	defer ole.NewProc("CoTaskMemFree").Call(uintptr(unsafe.Pointer(result)))
	return windows.UTF16PtrToString(result), nil
}
