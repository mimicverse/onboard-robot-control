// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

#![forbid(unsafe_code)]

use onboard_robot_control_sdk::{
    Client, MAX_REQUEST_JSON_BYTES, Operation, OperationKind, ReleaseTarget, Request,
};
use std::{
    env,
    ffi::OsStr,
    io::{self, BufRead, Read, Write},
    path::Path,
};

fn number(value: &OsStr) -> io::Result<u64> {
    value
        .to_str()
        .filter(|text| text.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid operation or grant number",
            )
        })
}

const USAGE: &str = "usage: onboard-robot-control-operator --socket /path release-grant NUMBER GRANT | query-release NUMBER | session | watch";

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args == ["--version"] {
        println!(
            "onboard-robot-control-operator {}",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }
    if args == ["--help"] || args == ["-h"] {
        println!("{USAGE}");
        return Ok(());
    }
    let usage = || io::Error::new(io::ErrorKind::InvalidInput, USAGE);
    let [flag, socket, command, values @ ..] = args.as_slice() else {
        return Err(usage());
    };
    let socket = Path::new(socket);
    if flag != "--socket" || !socket.is_absolute() {
        return Err(usage());
    }
    if command == "watch" && values.is_empty() {
        let mut client = Client::connect(socket)?;
        let mut output = io::stdout().lock();
        loop {
            serde_json::to_writer(&mut output, &client.next_observation()?)?;
            writeln!(output)?;
            output.flush()?;
        }
    }
    if command == "session" && values.is_empty() {
        let mut client = Client::connect(socket)?;
        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        let mut record = Vec::new();
        loop {
            record.clear();
            let bytes = (&mut input)
                .take((MAX_REQUEST_JSON_BYTES + 1) as u64)
                .read_until(b'\n', &mut record)?;
            if bytes == 0 {
                return Ok(());
            }
            let payload = match record.strip_suffix(b"\n") {
                Some(payload) => payload,
                None if bytes > MAX_REQUEST_JSON_BYTES => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "request exceeds SDK wire limit",
                    ));
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "request ended before its newline",
                    ));
                }
            };
            let request = serde_json::from_slice(payload)?;
            serde_json::to_writer(&mut output, &client.call(&request)?)?;
            writeln!(output)?;
            output.flush()?;
        }
    }
    let request = match (command.to_str(), values) {
        (Some("release-grant"), [operation, grant]) => Request::Release {
            number: number(operation)?,
            target: ReleaseTarget::Grant(number(grant)?),
        },
        (Some("query-release"), [operation]) => Request::Query(Operation {
            kind: OperationKind::Release,
            number: number(operation)?,
        }),
        _ => return Err(usage()),
    };
    let outcome = Client::connect(socket)?.call(&request)?;
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &outcome)?;
    writeln!(output)
}
