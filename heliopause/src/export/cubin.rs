/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! ELF transformations that preserve CUDA section and symbol indices.

use super::{ExportResult, invalid};
use std::collections::{BTreeMap, BTreeSet};

const EM_CUDA: u64 = 190;
const PT_LOAD: u32 = 1;
const PT_PHDR: u32 = 6;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_INFO_LINK: u64 = 0x40;
const SHN_LORESERVE: u16 = 0xff00;
const SHN_XINDEX: u16 = 0xffff;

#[derive(Clone, Debug)]
struct Section {
    name: usize,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: usize,
    size: usize,
    link: usize,
    info: u32,
    align: u64,
    stride: usize,
}
struct Elf<'a> {
    image: &'a [u8],
    offset: usize,
    names: usize,
    sections: Vec<Section>,
}
fn number(image: &[u8], offset: usize, size: usize) -> ExportResult<u64> {
    let bytes = image
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .ok_or_else(|| invalid("invalid cubin extent"))?,
        )
        .ok_or_else(|| invalid("invalid cubin extent"))?;
    let mut value = [0; 8];
    value[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}
fn put(image: &mut [u8], offset: usize, value: u64, size: usize) {
    image[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
}
fn overlap(a: usize, size: usize, b: usize, length: usize) -> bool {
    size > 0
        && length > 0
        && (a as u128) < b as u128 + length as u128
        && (b as u128) < a as u128 + size as u128
}
impl<'a> Elf<'a> {
    fn parse(image: &'a [u8]) -> ExportResult<Self> {
        if image.len() < 64 || &image[..6] != b"\x7fELF\x02\x01" {
            return Err(invalid("expected an ELF64 little-endian cubin"));
        }
        let offset = number(image, 40, 8)? as usize;
        let count = number(image, 60, 2)? as usize;
        let names = number(image, 62, 2)? as usize;
        if number(image, 58, 2)? != 64
            || names == 0
            || names >= count
            || offset
                .checked_add(count * 64)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid cubin ELF section table"));
        }
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 64;
            sections.push(Section {
                name: number(image, p, 4)? as usize,
                kind: number(image, p + 4, 4)? as u32,
                flags: number(image, p + 8, 8)?,
                addr: number(image, p + 16, 8)?,
                offset: number(image, p + 24, 8)? as usize,
                size: number(image, p + 32, 8)? as usize,
                link: number(image, p + 40, 4)? as usize,
                info: number(image, p + 44, 4)? as u32,
                align: number(image, p + 48, 8)?,
                stride: number(image, p + 56, 8)? as usize,
            });
        }
        Ok(Self {
            image,
            offset,
            names,
            sections,
        })
    }
    fn contents(&self, index: usize) -> ExportResult<&'a [u8]> {
        let s = self
            .sections
            .get(index)
            .ok_or_else(|| invalid("invalid cubin section reference"))?;
        if s.kind == 8 {
            return Err(invalid("invalid cubin section extent"));
        }
        self.image
            .get(
                s.offset
                    ..s.offset
                        .checked_add(s.size)
                        .ok_or_else(|| invalid("invalid cubin section extent"))?,
            )
            .ok_or_else(|| invalid("invalid cubin section extent"))
    }
    fn string(&self, table: usize, index: usize) -> ExportResult<&'a [u8]> {
        if self.sections.get(table).is_none_or(|s| s.kind != 3) {
            return Err(invalid("invalid cubin string reference"));
        }
        let data = self
            .contents(table)?
            .get(index..)
            .ok_or_else(|| invalid("invalid cubin string reference"))?;
        let end = data
            .iter()
            .position(|b| *b == 0)
            .ok_or_else(|| invalid("unterminated cubin string"))?;
        Ok(&data[..end])
    }
    fn symbols(
        &self,
        alternate: bool,
    ) -> ExportResult<Vec<(usize, usize, &'a [u8], u8, usize, u64, usize)>> {
        let mut result = Vec::new();
        for (index, s) in self.sections.iter().enumerate() {
            if s.kind != 2 && !(alternate && s.kind == 0x70000085) {
                continue;
            }
            if s.link == 0 || s.link >= self.sections.len() || s.stride != 24 || s.size % 24 != 0 {
                return Err(invalid("invalid cubin symbol table"));
            }
            self.contents(index)
                .map_err(|_| invalid("invalid cubin symbol table extent"))?;
            for p in (s.offset..s.offset + s.size).step_by(24) {
                result.push((
                    p,
                    s.link,
                    self.string(s.link, number(self.image, p, 4)? as usize)?,
                    self.image[p + 4] & 15,
                    number(self.image, p + 6, 2)? as usize,
                    number(self.image, p + 8, 8)?,
                    number(self.image, p + 16, 8)? as usize,
                ));
            }
        }
        Ok(result)
    }
}

pub(crate) fn strip_global_source(symbol: &str, data: &[u8]) -> ExportResult<Vec<u8>> {
    if !symbol.starts_with("assertFile_") {
        return Ok(data.to_vec());
    }
    if data.last() != Some(&0) {
        return Err(invalid(
            "CUDA assertion filename must be a terminated string",
        ));
    }
    let mut result = vec![0; data.len()];
    let length = 6.min(data.len() - 1);
    result[..length].copy_from_slice(&b"kernel"[..length]);
    Ok(result)
}

pub(crate) fn strip_debug(image: &[u8]) -> ExportResult<Vec<u8>> {
    let elf = Elf::parse(image)?;
    let mut debug = BTreeSet::new();
    for (i, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        if [b".debug".as_slice(), b".zdebug", b".nv_debug"]
            .iter()
            .any(|needle| name.windows(needle.len()).any(|w| w == *needle))
            || name == b".comment"
        {
            debug.insert(i);
        }
    }
    let mut result = image.to_vec();
    for &i in &debug {
        let s = &elf.sections[i];
        if s.flags & 2 != 0
            || s.offset
                .checked_add(s.size)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid or device-allocated cubin debug section"));
        }
        for (j, t) in elf.sections.iter().enumerate() {
            if !debug.contains(&j) && t.kind != 8 && overlap(s.offset, s.size, t.offset, t.size) {
                return Err(invalid("cubin debug section overlaps executable metadata"));
            }
        }
        result[s.offset..s.offset + s.size].fill(0);
        put(&mut result, elf.offset + i * 64 + 32, 0, 8);
    }
    for (_, _, name, kind, index, value, size) in elf.symbols(true)? {
        if kind != 1
            || !name.starts_with(b"assertFile_")
            || index == 0
            || index >= elf.sections.len()
        {
            continue;
        }
        let s = &elf.sections[index];
        if s.kind == 8
            || value
                .checked_add(size as u64)
                .is_none_or(|end| end > s.size as u64)
        {
            return Err(invalid("invalid CUDA assertion filename symbol"));
        }
        elf.contents(index)?;
        let start = s.offset + value as usize;
        let clean = strip_global_source(std::str::from_utf8(name)?, &image[start..start + size])?;
        result[start..start + size].copy_from_slice(&clean);
    }
    Ok(result)
}

pub(crate) fn global_symbols(image: &[u8]) -> ExportResult<Vec<String>> {
    let elf = Elf::parse(image)?;
    let mut result = BTreeSet::new();
    for (_, _, name, kind, index, _, size) in elf.symbols(false)? {
        if kind != 1 || size == 0 || index == 0 || index >= elf.sections.len() {
            continue;
        }
        let section_name = elf.string(elf.names, elf.sections[index].name)?;
        if section_name.starts_with(b".nv.global") || section_name.starts_with(b".nv.constant") {
            result.insert(std::str::from_utf8(name)?.to_owned());
        }
    }
    Ok(result.into_iter().collect())
}

fn is_debug_section(name: &[u8]) -> bool {
    [b".debug".as_slice(), b".zdebug", b".nv_debug"]
        .iter()
        .any(|needle| name.windows(needle.len()).any(|w| w == *needle))
        || name == b".comment"
}

fn sh_info_is_section(section: &Section, name: &[u8]) -> bool {
    if section.kind == SHT_SYMTAB || name.starts_with(b".text.") {
        return false;
    }
    if section.kind == SHT_REL
        || section.kind == SHT_RELA
        || (section.flags & SHF_INFO_LINK) != 0
        || name.starts_with(b".nv.info.")
        || name.starts_with(b".nv.shared.")
        || name.starts_with(b".nv.local.")
    {
        return true;
    }
    // Per-kernel constant banks (e.g. .nv.constant0.<fn>, .nv.constant2.<fn>) carry
    // the target .text.<fn> section index in sh_info even when SHF_INFO_LINK is omitted.
    if let Some(rest) = name.strip_prefix(b".nv.constant") {
        return rest.contains(&b'.');
    }
    false
}

fn align_up(value: usize, align: usize) -> usize {
    let align = align.max(1);
    if align.is_power_of_two() {
        (value + align - 1) & !(align - 1)
    } else {
        value.div_ceil(align) * align
    }
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    let target = align_up(out.len(), align);
    if target > out.len() {
        out.resize(target, 0);
    }
}

fn filter_global_nvinfo(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut o = 0usize;
    while o < raw.len() {
        if o + 4 > raw.len() {
            return None;
        }
        let fmt = raw[o];
        let attr = raw[o + 1];
        let rec_len = match fmt {
            1 | 2 | 3 => 4,
            4 => 4 + u16::from_le_bytes([raw[o + 2], raw[o + 3]]) as usize,
            _ => return None,
        };
        if o + rec_len > raw.len() {
            return None;
        }
        let rec = &raw[o..o + rec_len];
        o += rec_len;
        // Global .nv.info carries per-symbol EIATTR_MIN_STACK_SIZE (0x11),
        // EIATTR_FRAME_SIZE (0x12), and EIATTR_REGCOUNT (0x2f) as (u32 sym_idx, u32 val).
        if fmt == 4 && rec_len == 12 && matches!(attr, 0x11 | 0x12 | 0x2f) {
            let sym_idx = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]) as usize;
            if dead_syms.contains(&sym_idx) {
                continue;
            }
        }
        out.extend_from_slice(rec);
    }
    Some(out)
}

fn filter_callgraph(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    if raw.len() % 8 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw.chunks_exact(8) {
        let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if a != 0
            && b < 0xffff_fff0
            && (dead_syms.contains(&(a as usize)) || dead_syms.contains(&(b as usize)))
        {
            continue;
        }
        out.extend_from_slice(chunk);
    }
    Some(out)
}

/// Strip debug sections and assertion filenames, then compact out unreferenced
/// kernel sections when the cubin follows standard NVIDIA ELF64 layout.
///
/// Standalone modules (`keep_functions` empty) and cubins with stripped section
/// names, missing program headers, or non-standard segment layouts are returned
/// debug-stripped without structural pruning.
pub(crate) fn strip_and_prune(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Vec<u8>> {
    let clean = strip_debug(image)?;
    if keep_functions.is_empty() {
        return Ok(clean);
    }
    match try_prune_unused_kernels(&clean, keep_functions)? {
        Some(pruned) => {
            Elf::parse(&pruned)?;
            Ok(pruned)
        }
        None => Ok(clean),
    }
}

fn try_prune_unused_kernels(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<Vec<u8>>> {
    let elf = Elf::parse(image)?;
    let machine = number(image, 18, 2)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if machine != EM_CUDA
        || phnum == 0
        || phentsize != 56
        || elf.sections.len() >= SHN_LORESERVE as usize
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Ok(None);
    }

    // Verify standard NVIDIA segment invariants (vaddr == paddr == 0, RX/RW PT_LOAD + PT_PHDR).
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_type = number(image, p, 4)? as u32;
        let p_flags = number(image, p + 4, 4)? as u32;
        let p_vaddr = number(image, p + 16, 8)?;
        let p_paddr = number(image, p + 24, 8)?;
        if p_vaddr != 0 || p_paddr != 0 {
            return Ok(None);
        }
        match p_type {
            PT_PHDR => {}
            PT_LOAD if p_flags == 5 || p_flags == 6 => {}
            _ => return Ok(None),
        }
    }

    let mut sec_names: Vec<&[u8]> = Vec::with_capacity(elf.sections.len());
    let mut text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut symtab_idx: Option<usize> = None;
    for (si, s) in elf.sections.iter().enumerate() {
        if s.addr != 0 {
            return Ok(None);
        }
        let name = elf.string(elf.names, s.name)?;
        if si > 0 && name.is_empty() {
            return Ok(None);
        }
        sec_names.push(name);
        if let Some(rest) = name.strip_prefix(b".text.") {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            text_by_fn.insert(fn_name, si);
        } else if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Ok(None);
            }
            symtab_idx = Some(si);
        }
    }

    if text_by_fn.len() <= keep_functions.len() {
        return Ok(None);
    }
    let Some(symtab_idx) = symtab_idx else {
        return Ok(None);
    };
    let symtab_sec = &elf.sections[symtab_idx];
    let strtab_idx = symtab_sec.link;
    if strtab_idx == 0
        || strtab_idx >= elf.sections.len()
        || elf.sections[strtab_idx].kind != SHT_STRTAB
        || symtab_sec.stride != 24
        || symtab_sec.size % 24 != 0
    {
        return Ok(None);
    }

    let mut keep_text: BTreeSet<usize> = BTreeSet::new();
    for &fn_name in keep_functions {
        let Some(&si) = text_by_fn.get(fn_name) else {
            return Ok(None);
        };
        keep_text.insert(si);
    }

    // Parse all .symtab entries while preserving their original indices.
    let sym_bytes = elf.contents(symtab_idx)?;
    let sym_count = sym_bytes.len() / 24;
    struct Sym<'a> {
        info: u8,
        other: u8,
        shndx: u16,
        value: u64,
        size: u64,
        name: &'a [u8],
    }
    let mut syms: Vec<Sym<'_>> = Vec::with_capacity(sym_count);
    for chunk in sym_bytes.chunks_exact(24) {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_other = chunk[5];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        if st_shndx == SHN_XINDEX {
            return Ok(None);
        }
        let st_value = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let st_size = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let name = elf.string(strtab_idx, st_name)?;
        syms.push(Sym {
            info: st_info,
            other: st_other,
            shndx: st_shndx,
            value: st_value,
            size: st_size,
            name,
        });
    }

    // Retain any .text.* section referenced by non-debug relocation tables (e.g. .rel.nv.constant4).
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind != SHT_REL && s.kind != SHT_RELA {
            continue;
        }
        let target = s.info as usize;
        if target < sec_names.len() && is_debug_section(sec_names[target]) {
            continue;
        }
        if is_debug_section(sec_names[si]) {
            continue;
        }
        let stride = if s.kind == SHT_REL { 16 } else { 24 };
        let rel_bytes = elf.contents(si)?;
        if rel_bytes.len() % stride != 0 {
            return Ok(None);
        }
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if let Some(sym) = syms.get(r_sym) {
                let shx = sym.shndx as usize;
                if shx > 0 && shx < sec_names.len() && sec_names[shx].starts_with(b".text.") {
                    keep_text.insert(shx);
                }
            }
        }
    }

    // Build callgraph edges from .nv.callgraph.
    let mut cg_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind == SHT_CUDA_CALLGRAPH {
            let raw = elf.contents(si)?;
            if raw.len() % 8 != 0 {
                return Ok(None);
            }
            for chunk in raw.chunks_exact(8) {
                let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
                if a != 0 && b < 0xffff_fff0 && a < syms.len() && b < syms.len() {
                    cg_edges.entry(a).or_default().push(b);
                }
            }
        }
    }

    // Map .text.<fn> section index -> its .nv.info.<fn> section index (for EIATTR_EXTERNS).
    let mut info_for_text: BTreeMap<usize, usize> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind == SHT_CUDA_INFO && sec_names[si].starts_with(b".nv.info.") {
            let target = s.info as usize;
            if target > 0 && target < sec_names.len() {
                info_for_text.insert(target, si);
            }
        }
    }

    // Transitive closure over .nv.callgraph and per-function EIATTR_EXTERNS (0x0f).
    loop {
        let mut added = false;
        let mut new_secs = Vec::new();
        for (sym_idx, sym) in syms.iter().enumerate() {
            if !keep_text.contains(&(sym.shndx as usize)) {
                continue;
            }
            if let Some(callees) = cg_edges.get(&sym_idx) {
                for &callee in callees {
                    let shx = syms[callee].shndx as usize;
                    if shx > 0
                        && shx < sec_names.len()
                        && sec_names[shx].starts_with(b".text.")
                        && !keep_text.contains(&shx)
                    {
                        new_secs.push(shx);
                    }
                }
            }
        }
        for &text_si in &keep_text {
            let Some(&info_si) = info_for_text.get(&text_si) else {
                continue;
            };
            let raw = elf.contents(info_si)?;
            let mut o = 0usize;
            while o + 4 <= raw.len() {
                let fmt = raw[o];
                let attr = raw[o + 1];
                let rec_len = match fmt {
                    1 | 2 | 3 => 4,
                    4 => 4 + u16::from_le_bytes([raw[o + 2], raw[o + 3]]) as usize,
                    _ => break,
                };
                if o + rec_len > raw.len() {
                    break;
                }
                if fmt == 4 && attr == 0x0f && (rec_len - 4) % 4 == 0 {
                    for chunk in raw[o + 4..o + rec_len].chunks_exact(4) {
                        let ext_sym = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                        if let Some(sym) = syms.get(ext_sym) {
                            let shx = sym.shndx as usize;
                            if shx > 0
                                && shx < sec_names.len()
                                && sec_names[shx].starts_with(b".text.")
                                && !keep_text.contains(&shx)
                            {
                                new_secs.push(shx);
                            }
                        }
                    }
                }
                o += rec_len;
            }
        }
        for shx in new_secs {
            if keep_text.insert(shx) {
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    // Drop dead .text.* sections, debug sections, and any section whose sh_info targets a dropped section.
    let mut keep_sec = vec![true; elf.sections.len()];
    for (si, name) in sec_names.iter().enumerate().skip(1) {
        if is_debug_section(name) {
            keep_sec[si] = false;
        } else if name.starts_with(b".text.") && !keep_text.contains(&si) {
            keep_sec[si] = false;
        }
    }
    loop {
        let mut changed = false;
        for (si, s) in elf.sections.iter().enumerate().skip(1) {
            if !keep_sec[si] {
                continue;
            }
            if sh_info_is_section(s, sec_names[si]) {
                let target = s.info as usize;
                if target > 0 && target < keep_sec.len() && !keep_sec[target] {
                    keep_sec[si] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    if !keep_sec[symtab_idx]
        || !keep_sec[strtab_idx]
        || !keep_sec[elf.names]
        || keep_sec.iter().all(|&k| k)
    {
        return Ok(None);
    }

    let mut old_to_new_sec: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut new_secs_old_idx: Vec<usize> = Vec::new();
    for (si, &keep) in keep_sec.iter().enumerate() {
        if keep {
            old_to_new_sec[si] = Some(new_secs_old_idx.len());
            new_secs_old_idx.push(si);
        }
    }

    // Rebuild .shstrtab with surviving section names.
    let mut shstr_buf = vec![0u8];
    let mut new_sec_name_off = vec![0u32; elf.sections.len()];
    for &old_si in &new_secs_old_idx {
        let name = sec_names[old_si];
        if !name.is_empty() {
            new_sec_name_off[old_si] = shstr_buf.len() as u32;
            shstr_buf.extend_from_slice(name);
            shstr_buf.push(0);
        }
    }

    // Rebuild .symtab (keeping exact symbol indices) and compact .strtab.
    let mut str_buf = vec![0u8];
    let mut str_cache: BTreeMap<&[u8], u32> = BTreeMap::new();
    str_cache.insert(b"", 0);
    fn add_str<'a>(
        str_buf: &mut Vec<u8>,
        str_cache: &mut BTreeMap<&'a [u8], u32>,
        name: &'a [u8],
    ) -> u32 {
        if let Some(&off) = str_cache.get(name) {
            return off;
        }
        let off = str_buf.len() as u32;
        str_buf.extend_from_slice(name);
        str_buf.push(0);
        str_cache.insert(name, off);
        off
    }

    let mut dead_syms: BTreeSet<usize> = BTreeSet::new();
    let mut new_symtab = Vec::with_capacity(sym_bytes.len());
    for (idx, sym) in syms.iter().enumerate() {
        let mut entry = [0u8; 24];
        if idx == 0 {
            new_symtab.extend_from_slice(&entry);
            continue;
        }
        if sym.shndx == 0 || sym.shndx >= SHN_LORESERVE {
            let n_off = add_str(&mut str_buf, &mut str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, sym.shndx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else if let Some(new_shx) = old_to_new_sec.get(sym.shndx as usize).copied().flatten() {
            let n_off = add_str(&mut str_buf, &mut str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, new_shx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else {
            // Preserve local/global binding so symtab.sh_info stays valid; clear type, section, and name.
            dead_syms.insert(idx);
            entry[4] = sym.info & 0xf0;
        }
        new_symtab.extend_from_slice(&entry);
    }

    // Prepare payloads for surviving sections.
    let mut payloads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for &old_si in &new_secs_old_idx {
        let s = &elf.sections[old_si];
        if old_si == 0 || s.kind == SHT_NOBITS {
            continue;
        }
        if old_si == elf.names {
            payloads.insert(old_si, std::mem::take(&mut shstr_buf));
        } else if old_si == strtab_idx {
            payloads.insert(old_si, std::mem::take(&mut str_buf));
        } else if old_si == symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_symtab));
        } else if s.kind == SHT_CUDA_INFO && sec_names[old_si] == b".nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        }
    }

    // Partition surviving sections into non-ALLOC, RX PT_LOAD, and RW PT_LOAD.
    let mut non_alloc = Vec::new();
    let mut rx_alloc = Vec::new();
    let mut rw_alloc = Vec::new();
    for &old_si in &new_secs_old_idx {
        if old_si == 0 {
            continue;
        }
        let flags = elf.sections[old_si].flags;
        if (flags & SHF_ALLOC) == 0 {
            non_alloc.push(old_si);
        } else if (flags & SHF_WRITE) != 0 {
            rw_alloc.push(old_si);
        } else {
            rx_alloc.push(old_si);
        }
    }

    let mut out = vec![0u8; 64];
    let mut new_offsets = vec![0usize; elf.sections.len()];
    let mut new_sizes = vec![0usize; elf.sections.len()];

    let place = |old_si: usize,
                 out: &mut Vec<u8>,
                 new_offsets: &mut [usize],
                 new_sizes: &mut [usize]|
     -> ExportResult<()> {
        let s = &elf.sections[old_si];
        let align = s.align.max(1) as usize;
        if s.kind == SHT_NOBITS {
            new_offsets[old_si] = align_up(out.len(), align);
            new_sizes[old_si] = s.size;
            return Ok(());
        }
        pad_to(out, align);
        new_offsets[old_si] = out.len();
        if let Some(owned) = payloads.get(&old_si) {
            new_sizes[old_si] = owned.len();
            out.extend_from_slice(owned);
        } else {
            let slice = elf.contents(old_si)?;
            new_sizes[old_si] = slice.len();
            out.extend_from_slice(slice);
        }
        Ok(())
    };

    for &old_si in &non_alloc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    pad_to(&mut out, 8);
    let rx_start = out.len();
    for &old_si in &rx_alloc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }
    let rx_end = out.len();

    let has_rw = !rw_alloc.is_empty();
    let mut rw_start = 0usize;
    let mut rw_filesz = 0usize;
    let mut rw_memsz = 0usize;
    if has_rw {
        pad_to(&mut out, 8);
        rw_start = out.len();
        for &old_si in &rw_alloc {
            if elf.sections[old_si].kind != SHT_NOBITS {
                place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
            }
        }
        rw_filesz = out.len() - rw_start;
        let mut mem_cur = out.len();
        for &old_si in &rw_alloc {
            let s = &elf.sections[old_si];
            if s.kind == SHT_NOBITS {
                mem_cur = align_up(mem_cur, s.align.max(1) as usize);
                new_offsets[old_si] = mem_cur;
                new_sizes[old_si] = s.size;
                mem_cur += s.size;
            }
        }
        rw_memsz = mem_cur - rw_start;
    }

    // Section header table.
    pad_to(&mut out, 8);
    let new_shoff = out.len();
    for &old_si in &new_secs_old_idx {
        let mut sh = [0u8; 64];
        if old_si != 0 {
            let s = &elf.sections[old_si];
            let sh_link = if s.link == 0 {
                0
            } else {
                let Some(mapped) = old_to_new_sec.get(s.link).copied().flatten() else {
                    return Ok(None);
                };
                mapped as u32
            };
            let sh_info = if sh_info_is_section(s, sec_names[old_si]) && s.info != 0 {
                let Some(mapped) = old_to_new_sec.get(s.info as usize).copied().flatten() else {
                    return Ok(None);
                };
                mapped as u32
            } else {
                s.info
            };
            put(&mut sh, 0, new_sec_name_off[old_si] as u64, 4);
            put(&mut sh, 4, s.kind as u64, 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 16, s.addr, 8);
            put(&mut sh, 24, new_offsets[old_si] as u64, 8);
            put(&mut sh, 32, new_sizes[old_si] as u64, 8);
            put(&mut sh, 40, sh_link as u64, 4);
            put(&mut sh, 44, sh_info as u64, 4);
            put(&mut sh, 48, s.align, 8);
            put(&mut sh, 56, s.stride as u64, 8);
        }
        out.extend_from_slice(&sh);
    }

    // Program header table at the end, matching NVIDIA's layout.
    pad_to(&mut out, 8);
    let new_phoff = out.len();
    let new_phnum: usize = if has_rw { 4 } else { 3 };
    let ph_bytes = new_phnum * 56;
    let push_ph = |out: &mut Vec<u8>, p_type: u32, p_flags: u32, off: usize, filesz: usize, memsz: usize| {
        let mut ph = [0u8; 56];
        put(&mut ph, 0, p_type as u64, 4);
        put(&mut ph, 4, p_flags as u64, 4);
        put(&mut ph, 8, off as u64, 8);
        put(&mut ph, 32, filesz as u64, 8);
        put(&mut ph, 40, memsz as u64, 8);
        put(&mut ph, 48, 8, 8);
        out.extend_from_slice(&ph);
    };
    push_ph(&mut out, PT_PHDR, 5, new_phoff, ph_bytes, ph_bytes);
    push_ph(&mut out, PT_LOAD, 5, rx_start, rx_end - rx_start, rx_end - rx_start);
    if has_rw {
        push_ph(&mut out, PT_LOAD, 6, rw_start, rw_filesz, rw_memsz);
    }
    push_ph(&mut out, PT_LOAD, 5, new_phoff, ph_bytes, ph_bytes);

    // Patch ELF64 header.
    out[..64].copy_from_slice(&image[..64]);
    let new_shstrndx = old_to_new_sec[elf.names].unwrap();
    put(&mut out, 32, new_phoff as u64, 8);
    put(&mut out, 40, new_shoff as u64, 8);
    put(&mut out, 54, 56, 2);
    put(&mut out, 56, new_phnum as u64, 2);
    put(&mut out, 58, 64, 2);
    put(&mut out, 60, new_secs_old_idx.len() as u64, 2);
    put(&mut out, 62, new_shstrndx as u64, 2);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubin() -> Vec<u8> {
        let names = b"\0.strtab\0.symtab\0.text.descriptive_kernel\0.shstrtab\0.nv.global\0.debug_info\0.nv.info.descriptive_kernel\0";
        let strings = b"\0/private/source/descriptive_kernel\0weight_layout\0__assertfail\0.nv.reservedSmem.offset0\0";
        let find =
            |data: &[u8], name: &[u8]| data.windows(name.len()).position(|w| w == name).unwrap();
        let mut symbols = vec![0; 24];
        for (name, kind, index, size) in [
            (b"/private/source".as_slice(), 4u8, 0xfff1u64, 0),
            (b"descriptive_kernel", 0x12, 3, 16),
            (b"weight_layout", 0x11, 5, 8),
            (b"__assertfail", 0x12, 0, 0),
            (b".nv.reservedSmem.offset0", 0x11, 5, 8),
        ] {
            let mut symbol = vec![0; 24];
            put(&mut symbol, 0, find(strings, name) as u64, 4);
            symbol[4] = kind;
            put(&mut symbol, 6, index, 2);
            put(&mut symbol, 16, size, 8);
            symbols.extend(symbol);
        }
        let entries = [
            (b"".as_slice(), 0, 0, vec![], 0, 0),
            (b".strtab", 3, 0, strings.to_vec(), 0, 0),
            (b".symtab", 2, 0, symbols, 1, 24),
            (b".text.descriptive_kernel", 1, 6, (0..16).collect(), 0, 0),
            (b".shstrtab", 3, 0, names.to_vec(), 0, 0),
            (b".nv.global", 1, 3, b"constant".to_vec(), 0, 0),
            (b".debug_info", 1, 0, b"/private/kernel.py\0".to_vec(), 0, 0),
            (
                b".nv.info.descriptive_kernel",
                0x70000000,
                0,
                b"cuda metadata".to_vec(),
                2,
                0,
            ),
        ];
        let mut image = vec![0; 64 + entries.len() * 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 40, 64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, entries.len() as u64, 2);
        put(&mut image, 62, 4, 2);
        for (i, (name, kind, flags, data, link, stride)) in entries.iter().enumerate() {
            let p = 64 + i * 64;
            put(
                &mut image,
                p,
                if name.is_empty() {
                    0
                } else {
                    find(names, name) as u64
                },
                4,
            );
            put(&mut image, p + 4, *kind, 4);
            put(&mut image, p + 8, *flags, 8);
            let offset = image.len();
            put(&mut image, p + 24, offset as u64, 8);
            put(&mut image, p + 32, data.len() as u64, 8);
            put(&mut image, p + 40, *link, 4);
            put(&mut image, p + 56, *stride, 8);
            image.extend(data);
        }
        image
    }
    #[test]
    fn debug_stripping_preserves_executable_layout_and_symbol_names() {
        let original = cubin();
        let clean = strip_debug(&original).unwrap();
        for name in [b"descriptive_kernel".as_slice(), b"weight_layout"] {
            assert!(clean.windows(name.len()).any(|bytes| bytes == name));
        }
        assert_eq!(global_symbols(&clean).unwrap(), vec![".nv.reservedSmem.offset0", "weight_layout"]);
        let before = Elf::parse(&original).unwrap();
        let after = Elf::parse(&clean).unwrap();
        for i in [1, 2, 3, 4, 5, 7] {
            assert_eq!(before.contents(i).unwrap(), after.contents(i).unwrap());
            assert_eq!(before.sections[i].offset, after.sections[i].offset);
        }
        assert_eq!(after.sections[6].size, 0);
        assert!(clean[before.sections[6].offset..before.sections[6].offset + before.sections[6].size]
            .iter().all(|byte| *byte == 0));
    }
    #[test]
    fn debug_stripping_redacts_embedded_assertion_filenames() {
        let mut image = cubin();
        let symbol = image
            .windows(13)
            .position(|w| w == b"weight_layout")
            .unwrap();
        image[symbol..symbol + 13].copy_from_slice(b"assertFile_1\0");
        assert!(
            strip_debug(&image)
                .unwrap_err()
                .to_string()
                .contains("terminated string")
        );
        let start = Elf::parse(&image).unwrap().sections[5].offset;
        image[start..start + 8].copy_from_slice(b"/tmp/a\0\0");
        let clean = strip_debug(&image).unwrap();
        assert_eq!(&clean[start..start + 8], b"kernel\0\0");
    }

    #[test]
    fn assertion_source_redaction_preserves_size_and_termination() {
        for size in 1..20 {
            let mut source = vec![b'x'; size];
            source[size - 1] = 0;
            let clean = strip_global_source("assertFile_1", &source).unwrap();
            assert_eq!(clean.len(), size);
            assert_eq!(*clean.last().unwrap(), 0);
            assert!(clean.starts_with(&b"kernel"[..6.min(size - 1)]));
        }
        assert!(strip_global_source("assertFile_1", b"unterminated").is_err());
        assert_eq!(
            strip_global_source("other", b"/private/file").unwrap(),
            b"/private/file"
        );
    }

    fn multi_kernel_cubin(use_externs_attr: bool) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section indices:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: .symtab
        // 4: .nv.info (global)
        // 5: .nv.callgraph
        // 6: .nv.info.live_kernel (info=10)
        // 7: .nv.info.helper_fn (info=11)
        // 8: .nv.info.dead_kernel (info=12)
        // 9: .nv.constant0.live_kernel (info=10)
        // 10: .text.live_kernel
        // 11: .text.helper_fn
        // 12: .text.dead_kernel
        // 13: .nv.constant0.dead_kernel (info=12)
        // 14: .nv.global (RW)
        // 15: .debug_info
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");

        let mut symtab = vec![0u8; 24]; // sym 0 = NULL
        for (name_off, info, shndx, sz) in [
            (sym_live, 0x12u8, 10u16, 64u64),   // sym 1
            (sym_helper, 0x12u8, 11u16, 32u64), // sym 2
            (sym_dead, 0x12u8, 12u16, 4096u64), // sym 3
            (sym_glob, 0x11u8, 14u16, 16u64),   // sym 4
        ] {
            let mut e = [0u8; 24];
            put(&mut e, 0, name_off as u64, 4);
            e[4] = info;
            put(&mut e, 6, shndx as u64, 2);
            put(&mut e, 16, sz, 8);
            symtab.extend_from_slice(&e);
        }

        // Global .nv.info with EIATTR_REGCOUNT (0x2f) for sym 1 (live) and sym 3 (dead).
        let mut global_info = Vec::new();
        for (sym_i, regs) in [(1u32, 32u32), (3u32, 64u32)] {
            global_info.extend_from_slice(&[4, 0x2f, 8, 0]);
            global_info.extend_from_slice(&sym_i.to_le_bytes());
            global_info.extend_from_slice(&regs.to_le_bytes());
        }

        // Either wire live_kernel -> helper_fn through .nv.callgraph OR through EIATTR_EXTERNS (0x0f).
        let mut callgraph = Vec::new();
        if !use_externs_attr {
            callgraph.extend_from_slice(&1u32.to_le_bytes());
            callgraph.extend_from_slice(&2u32.to_le_bytes());
        }
        // Dead edge: dead_kernel -> dead_kernel
        callgraph.extend_from_slice(&3u32.to_le_bytes());
        callgraph.extend_from_slice(&3u32.to_le_bytes());
        // Sentinel entry
        callgraph.extend_from_slice(&0u32.to_le_bytes());
        callgraph.extend_from_slice(&0xffff_ffffu32.to_le_bytes());

        let mut live_info = Vec::new();
        if use_externs_attr {
            live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            live_info.extend_from_slice(&2u32.to_le_bytes());
        } else {
            live_info.extend_from_slice(&[3, 0x19, 0x10, 0]);
        }

        let name_offs = [
            0,
            add_sh(b".shstrtab"),
            add_sh(b".strtab"),
            add_sh(b".symtab"),
            add_sh(b".nv.info"),
            add_sh(b".nv.callgraph"),
            add_sh(b".nv.info.live_kernel"),
            add_sh(b".nv.info.helper_fn"),
            add_sh(b".nv.info.dead_kernel"),
            add_sh(b".nv.constant0.live_kernel"),
            add_sh(b".text.live_kernel"),
            add_sh(b".text.helper_fn"),
            add_sh(b".text.dead_kernel"),
            add_sh(b".nv.constant0.dead_kernel"),
            add_sh(b".nv.global"),
            add_sh(b".debug_info"),
        ];

        let payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            global_info,
            callgraph,
            live_info,
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            vec![0xaa; 64],
            vec![0x11; 64],
            vec![0x22; 32],
            vec![0xdd; 4096],
            vec![0xcc; 256],
            vec![0x55; 16],
            b"/tmp/private.cu\0".to_vec(),
        ];

        // (kind, flags, link, info, align, stride)
        let meta: [(u32, u64, u32, u32, u64, u64); 16] = [
            (0, 0, 0, 0, 0, 0),
            (SHT_STRTAB, 0, 0, 0, 1, 0),
            (SHT_STRTAB, 0, 0, 0, 1, 0),
            (SHT_SYMTAB, 0, 2, 1, 8, 24),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 0),
            (SHT_CUDA_INFO, 0, 3, 10, 4, 0),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 11, 4, 0),
            (SHT_CUDA_INFO, 0, 3, 12, 4, 0),
            (1, SHF_ALLOC, 0, 10, 4, 0),
            (1, SHF_ALLOC | 4, 3, (32 << 24) | 1, 128, 0),
            (1, SHF_ALLOC | 4, 3, (16 << 24) | 2, 128, 0),
            (1, SHF_ALLOC | 4, 3, (64 << 24) | 3, 128, 0),
            (1, SHF_ALLOC, 0, 12, 4, 0),
            (1, SHF_ALLOC | SHF_WRITE, 0, 0, 8, 0),
            (1, 0, 0, 0, 1, 0),
        ];

        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; 16];
        for i in 1..16 {
            pad_to(&mut image, meta[i].4.max(1) as usize);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..16 {
            let mut sh = [0u8; 64];
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, payloads[i].len() as u64, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        for (p_type, p_flags, off, sz) in [
            (PT_PHDR, 5u32, phoff, 4 * 56),
            (PT_LOAD, 5, offsets[9], offsets[14] - offsets[9]),
            (PT_LOAD, 6, offsets[14], 16),
            (PT_LOAD, 5, phoff, 4 * 56),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, sz as u64, 8);
            put(&mut ph, 40, sz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 4, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, 16, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn pruning_removes_dead_kernels_and_keeps_callees_and_globals() {
        for use_externs in [false, true] {
            let original = multi_kernel_cubin(use_externs);
            let keep = BTreeSet::from(["live_kernel"]);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 4000);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(11).any(|w| w == b".debug_info"));

            let elf = Elf::parse(&pruned).unwrap();
            let names: BTreeSet<String> = elf
                .sections
                .iter()
                .map(|s| std::str::from_utf8(elf.string(elf.names, s.name).unwrap()).unwrap().to_owned())
                .collect();
            assert!(names.contains(".text.live_kernel"));
            assert!(names.contains(".text.helper_fn"));
            assert!(names.contains(".nv.info.live_kernel"));
            assert!(names.contains(".nv.constant0.live_kernel"));
            assert!(names.contains(".nv.global"));
            assert!(!names.contains(".text.dead_kernel"));
            assert!(!names.contains(".nv.info.dead_kernel"));
            assert!(!names.contains(".nv.constant0.dead_kernel"));

            // Verify live companion sh_info remapped to the new .text.live_kernel section index.
            let live_text_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".text.live_kernel")
                .unwrap();
            let live_c0_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.constant0.live_kernel")
                .unwrap();
            assert_eq!(elf.sections[live_c0_si].info as usize, live_text_si);

            // Global .nv.info keeps sym 1 (live) and drops sym 3 (dead).
            let ginfo_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.info")
                .unwrap();
            assert_eq!(elf.contents(ginfo_si).unwrap().len(), 12);
            // Global symbol remains intact and discoverable.
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
        }
    }

    #[test]
    fn pruning_preserves_standalone_and_no_phdr_modules() {
        let original = multi_kernel_cubin(false);
        let standalone = strip_and_prune(&original, &BTreeSet::new()).unwrap();
        assert_eq!(standalone, strip_debug(&original).unwrap());

        let no_phdr = cubin();
        let kept = strip_and_prune(&no_phdr, &BTreeSet::from(["descriptive_kernel"])).unwrap();
        assert_eq!(kept, strip_debug(&no_phdr).unwrap());
    }
}
