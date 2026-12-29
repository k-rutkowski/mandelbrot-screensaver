use std::{collections::VecDeque, time::Duration, time::Instant};

const FPS_WINDOW: Duration = Duration::from_secs(1);
const TEXT: [u8; 9] = [b'F', b'P', b'S', b' ', 0, 0, 0, b'.', 0];

#[derive(Default)]
pub(crate) struct FpsCounter {
    frames: VecDeque<Instant>,
}

impl FpsCounter {
    pub(crate) fn record_frame(&mut self, at: Instant) {
        self.frames.push_back(at);
        while self.frames.len() > 2
            && at.saturating_duration_since(*self.frames.front().expect("non-empty FPS window"))
                > FPS_WINDOW
        {
            self.frames.pop_front();
        }
    }

    /// Return the recent presentation rate in tenths of a frame per second.
    pub(crate) fn fps_tenths(&self) -> u32 {
        let (Some(first), Some(last)) = (self.frames.front(), self.frames.back()) else {
            return 0;
        };
        let elapsed = last.saturating_duration_since(*first).as_secs_f64();
        if elapsed <= 0.0 {
            return 0;
        }
        (((self.frames.len() - 1) as f64 / elapsed) * 10.0)
            .round()
            .clamp(0.0, 9999.0) as u32
    }
}

pub(crate) fn draw_fps_overlay(pixels: &mut [u8], width: u32, height: u32, fps_tenths: u32) {
    let Some(expected_len) = usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|area| area.checked_mul(4))
    else {
        return;
    };
    if pixels.len() != expected_len || width == 0 || height == 0 {
        return;
    }

    let scale = (height / 480).clamp(2, 4) as usize;
    let panel_width = 40 * scale;
    let panel_height = 9 * scale;
    let margin = 2 * scale;
    let x = (width as usize).saturating_sub(panel_width + margin);
    let y = margin;
    fill_rect(
        pixels,
        (width as usize, height as usize),
        (x, y, panel_width, panel_height),
        [12, 14, 18, 255],
    );

    let integer = (fps_tenths / 10).min(999);
    let fraction = fps_tenths % 10;
    let digits = [integer / 100, (integer / 10) % 10, integer % 10];
    let mut text = TEXT;
    text[4] = if digits[0] == 0 {
        b' '
    } else {
        b'0' + digits[0] as u8
    };
    text[5] = if digits[0] == 0 && digits[1] == 0 {
        b' '
    } else {
        b'0' + digits[1] as u8
    };
    text[6] = b'0' + digits[2] as u8;
    text[8] = b'0' + fraction as u8;

    let text_x = x + 2 * scale;
    let text_y = y + 2 * scale;
    for (index, character) in text.into_iter().enumerate() {
        let rows = glyph_rows(character);
        for (row, bits) in rows.into_iter().enumerate() {
            for column in 0..3 {
                if bits & (1 << (2 - column)) != 0 {
                    fill_rect(
                        pixels,
                        (width as usize, height as usize),
                        (
                            text_x + (index * 4 + column) * scale,
                            text_y + row * scale,
                            scale,
                            scale,
                        ),
                        [255, 255, 255, 255],
                    );
                }
            }
        }
    }
}

fn fill_rect(
    pixels: &mut [u8],
    dimensions: (usize, usize),
    rect: (usize, usize, usize, usize),
    color: [u8; 4],
) {
    let (width, height) = dimensions;
    let (x, y, rect_width, rect_height) = rect;
    let end_x = x.saturating_add(rect_width).min(width);
    let end_y = y.saturating_add(rect_height).min(height);
    for row in y.min(height)..end_y {
        for column in x.min(width)..end_x {
            let offset = (row * width + column) * 4;
            pixels[offset..offset + 4].copy_from_slice(&color);
        }
    }
}

fn glyph_rows(character: u8) -> [u8; 5] {
    match character {
        b'0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        b'1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        b'2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        b'3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        b'4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        b'5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        b'6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        b'7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        b'8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        b'9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        b'P' => [0b110, 0b101, 0b110, 0b100, 0b100],
        b'S' => [0b111, 0b100, 0b111, 0b001, 0b111],
        b'.' => [0, 0, 0, 0, 0b010],
        _ => [0; 5],
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{FpsCounter, draw_fps_overlay};

    #[test]
    fn recent_rate_uses_the_sliding_one_second_window() {
        let start = Instant::now();
        let mut counter = FpsCounter::default();
        for frame in 0..=4 {
            counter.record_frame(start + Duration::from_millis(frame * 250));
        }
        assert_eq!(counter.fps_tenths(), 40);

        counter.record_frame(start + Duration::from_millis(1500));
        assert_eq!(counter.fps_tenths(), 30);
    }

    #[test]
    fn overlay_draws_in_the_top_right_without_touching_other_pixels() {
        let (width, height) = (320, 180);
        let mut pixels = vec![40; width * height * 4];
        draw_fps_overlay(&mut pixels, width as u32, height as u32, 123);

        let panel_x = width - 40 * 2 - 2 * 2;
        let panel_y = 2 * 2;
        let panel_offset = (panel_y * width + panel_x) * 4;
        assert_eq!(&pixels[panel_offset..panel_offset + 4], &[12, 14, 18, 255]);

        let white_pixels = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| **pixel == [255, 255, 255, 255])
            .count();
        assert!(white_pixels > 0);
        let bottom_right = ((height - 1) * width + width - 1) * 4;
        assert_eq!(&pixels[bottom_right..bottom_right + 4], &[40; 4]);
    }

    #[test]
    fn overlay_safely_clips_to_tiny_buffers() {
        draw_fps_overlay(&mut [0; 4], 1, 1, 0);
    }
}
