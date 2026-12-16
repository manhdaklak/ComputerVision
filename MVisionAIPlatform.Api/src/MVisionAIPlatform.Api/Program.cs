using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Api.Endpoints;
using MVisionAIPlatform.Api.ErrorHandling;
using MVisionAIPlatform.Api.Middleware;
using MVisionAIPlatform.Api.Options;
using MVisionAIPlatform.Application;
using MVisionAIPlatform.Infrastructure;
using MVisionAIPlatform.Infrastructure.VisionEngine;
using MVisionAIPlatform.Shared.Constants;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddApplication();
builder.Services.AddInfrastructure(builder.Configuration);

builder.Services.AddOptions<InspectionOptions>()
    .BindConfiguration(InspectionOptions.SectionName)
    .ValidateDataAnnotations()
    .ValidateOnStart();
builder.Services.AddOptions<CorsSettings>().BindConfiguration(CorsSettings.SectionName);

// Dung lượng multipart tối đa theo cấu hình (lớn nhất giữa một ảnh và một batch, cộng phần dư); từng endpoint tự kiểm giới hạn của mình.
builder.Services.AddOptions<Microsoft.AspNetCore.Http.Features.FormOptions>()
    .Configure<IOptions<VisionEngineOptions>, IOptions<InspectionOptions>>((form, engine, batch) =>
        form.MultipartBodyLengthLimit = Math.Max(engine.Value.MaxImageBytes, batch.Value.MaxBatchBytes)
            + UploadRules.MultipartOverheadBytes);

builder.Services.AddCors();
builder.Services.AddOptions<Microsoft.AspNetCore.Cors.Infrastructure.CorsOptions>()
    .Configure<IOptions<CorsSettings>>((cors, settings) =>
    {
        var origins = settings.Value.AllowedOrigins;
        if (origins.Length > 0)
        {
            cors.AddDefaultPolicy(policy => policy
                .WithOrigins(origins)
                .AllowAnyHeader()
                .AllowAnyMethod()
                .WithExposedHeaders(HeaderNames.CorrelationId));
        }
    });

// Mặc định "web" cho phép số đọc từ chuỗi; ở đây chỉ ghi JSON nên đặt Strict để schema OpenAPI ghi đúng kiểu số.
builder.Services.ConfigureHttpJsonOptions(options =>
    options.SerializerOptions.NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.Strict);

builder.Services.AddProblemDetails();
builder.Services.AddExceptionHandler<ApiExceptionHandler>();
builder.Services.AddOpenApi(options =>
    // Enum nullable bị sinh thêm `null` vào danh sách giá trị; khả năng null đã được nói bởi oneOf của thuộc tính.
    options.AddSchemaTransformer((schema, _, _) =>
    {
        if (schema.Enum is { } values)
        {
            for (var i = values.Count - 1; i >= 0; i--)
            {
                if (values[i] is null)
                {
                    values.RemoveAt(i);
                }
            }
        }

        return Task.CompletedTask;
    }));

var app = builder.Build();

app.UseMiddleware<CorrelationIdMiddleware>();
app.UseExceptionHandler();
app.UseCors();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.MapHealthEndpoints();
app.MapInspectionEndpoints();
app.MapBatchEndpoints();

app.Run();

public partial class Program;
